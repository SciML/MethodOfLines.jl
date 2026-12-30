# Reverse-mode hooks behind the rules SciMLBase provides for `sol[sym]`, `sol[sym, inds...]`
# and `sol(args...; dv)`. `solve` builds the wrapper from the solver's solution inside the
# differentiated call, and the wrapper is indexed and interpolated by symbols; the hooks map a
# cotangent of a field or of an interpolation back to the solver's solution, the reverse of
# `PDETimeSeriesSolution(sol, metadata)` and `PDENoTimeSolution(sol, metadata)`.

# Cotangent of `A.original_sol` for a cotangent `Δ` of the array `A[dv]`. A grid point that is
# an unknown is gathered from the state vector by its index; the others, such as eliminated
# boundary points, go through observed functions.
function field_cotangent(A::SciMLBase.AbstractPDESolution, dv, Δ)
    sol = A.original_sol
    odesys = sol.prob.f.sys
    discu = get(A.disc_data.discretespace.discvars, dv, nothing)
    discu === nothing && throw(not_implemented(dv))
    idxs = grid_indices(odesys, discu)
    # In groups, because the time to compile the rule of a function grows faster than its length.
    groups = map(Iterators.partition(findall(isnothing, idxs), 32)) do obs
        return obs => grid_observed_function(sol, discu, obs)
    end
    return state_cotangent(A, dv, Δ, idxs, groups)
end

# The observed function of the elements `obs` of `discu`, valued in floats: a constant point,
# such as a homogeneous Dirichlet boundary, evaluates to an integer, which has no tangent.
function grid_observed_function(sol, discu, obs)
    g = SymbolicIndexingInterface.observed(sol, [safe_unwrap(discu[I]) for I in obs])
    return (args...) -> float.(g(args...))
end

zero_states(A::SciMLBase.PDETimeSeriesSolution) = [zero(u) for u in A.original_sol.u]
zero_states(A::SciMLBase.PDENoTimeSolution) = zero(A.original_sol.u)

function scatter_states!(Δu, Δ, idxs)
    for I in CartesianIndices(idxs)
        i = idxs[I]
        i === nothing || (Δu[i] += Δ[I])
    end
    return Δu
end

# One state cotangent per saved time, and one observed term `(f, k, δ)` per saved time and group,
# with time the first or the last argument of `dv`.
function state_cotangent(A::SciMLBase.PDETimeSeriesSolution, dv, Δ, idxs, groups)
    time_first = isequal(arguments(safe_unwrap(dv))[1], A.disc_data.discretespace.time)
    Δu = zero_states(A)
    observed = Tuple{Any, Int, Any}[]
    for k in eachindex(Δu)
        Δk = time_first ? selectdim(Δ, 1, k) : selectdim(Δ, ndims(Δ), k)
        scatter_states!(Δu[k], Δk, idxs)
        for (obs, f) in groups
            δ = [Δk[I] for I in obs]
            any(!iszero, δ) && push!(observed, (f, k, δ))
        end
    end
    return (; u = Δu, observed)
end

function state_cotangent(A::SciMLBase.PDENoTimeSolution, dv, Δ, idxs, groups)
    Δu = scatter_states!(zero_states(A), Δ, idxs)
    observed = Tuple{Any, Any}[]
    for (obs, f) in groups
        δ = [Δ[I] for I in obs]
        any(!iszero, δ) && push!(observed, (f, δ))
    end
    return (; u = Δu, observed)
end

# The dependent variable behind an index: a dependent variable of the system, or the flattened
# name of an array-indexed one, `u[1](t, x)`. A complex-valued field, typed or not, is stored as
# two real ones and has no rule.
function indexed_dependent_variable(A::SciMLBase.AbstractPDESolution, sym)
    sym isa Complex && return nothing
    idv = sym_to_index(sym, A.dvs)
    idv === nothing || return A.dvs[idv]
    for (u, replaced) in A.disc_data.discretespace.vars.replaced_vars
        isequal(safe_unwrap(sym), safe_unwrap(replaced)) && return Num(u)
    end
    return nothing
end

independent_variable(A::SciMLBase.AbstractPDESolution, sym) = sym_to_index(sym, A.ivs) !== nothing

function not_implemented(sym)
    return ArgumentError(lazy"Reverse-mode differentiation of the solution is not implemented for $sym.")
end

# `sol[sym]` and `sol[sym, inds...]`: the grid has no cotangent, a field goes back to the
# solver's solution. Complex-valued variables, reconstructed from their real and imaginary
# parts, are not covered.
function SciMLBase.pde_index_cotangent(
        A::SciMLBase.AbstractPDESolution{T, N, S, D}, sym, Δ
    ) where {T, N, S, D <: MOLMetadata}
    sym isa Union{Num, Symbol} || throw(not_implemented(sym))
    independent_variable(A, sym) && return nothing
    dv = indexed_dependent_variable(A, sym)
    dv === nothing && throw(not_implemented(sym))
    return field_cotangent(A, dv, Δ)
end

# The cell of the linear interpolation along one axis that contains `c`, the same choice
# Interpolations makes: the index of its lower node, the position of `c` in it and its inverse
# length. A solution saved at a single time has one node in time and no slope along it.
function linear_cell(nodes, c)
    length(nodes) == 1 && return 1, false, false
    i = clamp(searchsortedfirst(nodes, c) - 1, 1, length(nodes) - 1)
    h = nodes[i + 1] - nodes[i]
    iszero(h) && return i, false, false # two states saved at the same time
    return i, (c - nodes[i]) / h, inv(h)
end

# Cotangents of `A.original_sol` and of the evaluation points for a cotangent `Δ` of the
# interpolation of `dv` at `points`, numbers or vectors in the order of the arguments of `dv`.
# The interpolation is linear along each axis, so the cotangent of a value goes to the corners
# of its cell with the weights of the evaluation, and from there back as for `A[dv]`; the
# cotangent of a coordinate is the slope of the interpolation there.
function interpolation_cotangent(A::SciMLBase.AbstractPDESolution, dv, points, Δ)
    field = A.u[dv]
    nodes = interpolation_nodes(safe_unwrap(dv), A.ivs, A.ivdomain, A.disc_data.discretespace)
    corners = Iterators.product(map(x -> length(x) == 1 ? (0,) : (0, 1), nodes)...)
    points = map(p -> p isa Number ? (p,) : p, points)
    Δfield = zero(field)
    Δpoints = map(p -> zeros(eltype(field), length(p)), points)
    for (k, J) in enumerate(Iterators.product(map(eachindex, points)...))
        δ = Δ[k]
        δ isa Number && !iszero(δ) || continue
        cells = ntuple(d -> linear_cell(nodes[d], points[d][J[d]]), length(nodes))
        # A staggered field extends its end cells beyond the nodes; beyond those of two axes at once
        # the extension is not the product of the weights.
        count(cell -> !(0 <= cell[2] <= 1), cells) > 1 && throw(
            ArgumentError(lazy"Reverse-mode differentiation of the interpolation of $dv is not implemented for a point beyond its nodes along two axes.")
        )
        for corner in corners
            I = CartesianIndex(map((cell, e) -> cell[1] + e, cells, corner))
            w = map((cell, e) -> e == 1 ? cell[2] : 1 - cell[2], cells, corner)
            Δfield[I] += δ * prod(w)
            for d in eachindex(cells)
                slope = prod(e == d ? (2 * corner[d] - 1) * cells[d][3] : w[e] for e in eachindex(w))
                Δpoints[d][J[d]] += δ * slope * field[I]
            end
        end
    end
    return field_cotangent(A, dv, Δfield), Δpoints
end

# `sol(args...; dv)`: numbers, vectors and colons in the order of the arguments of `dv`, or of
# `sol.ivs` when `dv` is not given and every dependent variable is interpolated.
function SciMLBase.pde_call_cotangent(
        A::SciMLBase.AbstractPDESolution{T, N, S, D}, args, dv, Δ
    ) where {T, N, S, D <: MOLMetadata}
    # The interpolated variables, each with the positions of its arguments and its cotangent.
    terms = if dv === nothing
        [
            (dvi, _iv_indices(A, dvi), Δi) for (dvi, Δi) in zip(A.dvs, Δ)
                if Δi isa Union{Number, AbstractArray} # otherwise an entry without a cotangent
        ]
    else
        cdv = indexed_dependent_variable(A, dv)
        cdv === nothing && throw(not_implemented(dv))
        [(cdv, eachindex(args), Δ)]
    end
    points = _grid_args(A, args, dv)
    Δsol = (; u = zero_states(A), observed = Any[])
    Δargs = Any[nothing for _ in args]
    for (dvi, positions, Δi) in terms
        c, Δpoints = interpolation_cotangent(A, dvi, points[positions], Δi)
        Δsol.u .+= c.u
        append!(Δsol.observed, c.observed)
        for (i, Δp) in zip(positions, Δpoints)
            args[i] isa Colon && continue
            Δp = args[i] isa Number ? only(Δp) : Δp
            Δargs[i] = Δargs[i] === nothing ? Δp : Δargs[i] + Δp
        end
    end
    return Δsol, Tuple(Δargs)
end
