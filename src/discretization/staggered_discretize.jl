function SciMLBase.discretize(
        pdesys::PDESystem,
        discretization::MOLFiniteDifference{G};
        analytic = nothing, checks = true, fallback = true, kwargs...
    ) where {G <: StaggeredGrid}
    return _staggered_problem(pdesys, discretization, analytic, checks, kwargs)
end

# `kwargs` go to the problem constructor, which may be given names such as `analytic` that
# `discretize` reads itself, so they are collected apart from those.
function _staggered_problem(pdesys, discretization, analytic, checks, kwargs)
    reject_point_ports(pdesys, "discretize")
    sys, tspan = SciMLBase.symbolic_discretize(pdesys, discretization; checks)
    # As in the generic method, `analytic` needs the compiled `ODEFunction`. `fallback` is
    # accepted for the same signature: no `DAEProblem` is tried here to fall back from.
    if analytic !== nothing && tspan !== nothing
        return _ode_problem(sys, tspan, pdesys, discretization; analytic, kwargs...)
    end
    return try
        simpsys = mtkcompile(sys)
        if tspan === nothing
            add_metadata!(getmetadata(sys, ModelingToolkit.ProblemTypeCtx, nothing), sys)
            unkns = get_unknowns(simpsys)
            return prob = NonlinearProblem(
                simpsys, unkns .=> ones(length(unkns));
                discretization.kwargs..., kwargs...
            )
        else
            mol_metadata = getmetadata(simpsys, ModelingToolkit.ProblemTypeCtx, nothing)
            add_metadata!(mol_metadata, sys)
            prob = ODEProblem(
                simpsys, nothing, tspan;
                discretization.kwargs...,
                kwargs...
            )
            return staggered_split(prob, simpsys, edge_aligned_dims(discretization))
        end
    catch e
        error_analysis(sys, e)
    end
end

# The positional form of an earlier signature, kept as it was: `analytic` is ignored, and
# further arguments, `keyword => value` pairs, are passed on as keywords.
function SciMLBase.discretize(
        pdesys::PDESystem, discretization::MOLFiniteDifference{G}, analytic, args...
    ) where {G <: StaggeredGrid}
    return _staggered_problem(pdesys, discretization, nothing, true, args)
end

# `f1` and `f2` hold the time derivatives of two groups that 2-colour the coupling graph
# of the variables, as `staggered_groups` does, so that every coupled pair straddles the
# two halves. Of each connected component, `f1` takes the colour of the variables edge
# aligned in an odd number of directions, so a pure Yee system splits into E and H as its
# staggering sets them. Constant fields go in `f2`. A coupling graph with a cycle of odd
# length has no such colouring, and then, as before the coupling graph was used, `f1` holds
# the time derivatives of the variables edge aligned in an odd number of directions and `f2`
# the rest; some coupled pairs then share a half. Each half generates its own rows of `sys`
# on their own and zeroes the rest, so `f1 + f2` is exactly `f` either way, with time,
# parameters and boundary values live.
function staggered_split(prob, sys, edge_dims)
    nedge = Dict(nameof(op) => length(dims) for (op, dims) in edge_dims)
    isodd_edge(v) = isodd(get(nedge, nameof(operation(v)), 0))
    # `mtkcompile` leaves one `D(u[i]) ~ rhs` per unknown, in the order of the unknowns
    eqs = get_eqs(sys)
    owner = map(eq -> _parent_array(only(arguments(eq.lhs))), eqs)
    isconstant = map(eq -> isequal(unwrap_const(eq.rhs), 0), eqs)
    colour = _coupling_colours(eqs[.!isconstant], owner[.!isconstant]; first = isodd_edge)
    isf1 = colour isa Dict ? [get(colour, v, 2) == 1 for v in owner] : map(isodd_edge, owner)
    rows1, rows2 = findall(isf1), findall(!, isf1)
    rhs(rows) = ModelingToolkit.generate_rhs(
        Setfield.@set(sys.eqs = eqs[rows]);
        expression = Val{false}, wrap_gfw = Val{true}
    )
    g1, g2 = rhs(rows1), rhs(rows2)
    f1(du, u, p, t) = (g1(view(du, rows1), u, p, t); du[rows2] .= 0; nothing)
    f2(du, u, p, t) = (g2(view(du, rows2), u, p, t); du[rows1] .= 0; nothing)
    f = SplitFunction(f1, f2; sys = prob.f.sys, observed = prob.f.observed)
    return SplitODEProblem(f, prob.u0, prob.tspan, prob.p; prob.kwargs...)
end

# Colour 1 or 2 for each of `owner`, the variables whose time derivatives `derivs` give, so
# that no variable shares a colour with one in its time derivative's right hand side. The
# first variable of each connected component, taking the variables that satisfy `first`
# before the others and each in order, gets colour 1. If a cycle of odd length leaves no
# such colouring, return instead a coupled pair of variables on it.
function _coupling_colours(derivs, owner; first = Returns(false))
    vars = unique(owner)
    vars = [filter(first, vars); filter(!first, vars)]
    coupled = Dict(v => Set{Any}() for v in vars)
    for (eq, v) in zip(derivs, owner), x in Symbolics.get_variables(eq.rhs)
        w = _parent_array(x)
        if haskey(coupled, w) && !isequal(w, v)
            push!(coupled[v], w)
            push!(coupled[w], v)
        end
    end
    colour = Dict{Any, Int}()
    for root in vars
        haskey(colour, root) && continue
        colour[root] = 1
        queue = [root]
        while !isempty(queue)
            v = popfirst!(queue)
            for w in coupled[v]
                if !haskey(colour, w)
                    colour[w] = 3 - colour[v]
                    push!(queue, w)
                elseif colour[w] == colour[v]
                    return (v, w)
                end
            end
        end
    end
    return colour
end

"""
    staggered_groups(prob::DAEProblem; lossy = false, fuse_broadcasts = true, kwargs...)

Split the differential equations of `prob`, a `DAEProblem(pdesys, disc)` on a staggered
grid, into the two groups a leapfrog alternates between, and generate each group's right
hand side on its own, so that each half step evaluates only its own equations.

Returns `(; groups, constant, algebraic)`:

  - `groups` holds two `(; f, update!, states)`. `f(dv, u, p, t)` writes the time
    derivatives of the states `states` at the full state `u`, in that order: `dv[k]` is
    `du[states[k]]`. Taking `v = u[states]` as a partitioned state therefore needs no
    gather. `f` reads all of `u`, so both halves of a partitioned state are scattered into
    one full state first.
  - `update!(u, p, t, dt)` steps the group's states in place, `u[states] .+= dt .* dv`,
    without `dv`: each variable's regions are written straight into its block of `u`. With
    `lossy = true` it is `update!(u, p, t, dt, a, b)`, `u[states] .= a[states] .* u[states]
    .+ b[states] .* dv`, for per-state coefficient vectors `a` and `b` laid out like `u`.
    `fuse_broadcasts` and `kwargs` are passed to the code generation of `update!`.
    An equation that reads a state its group writes, other than its own, would race with
    the in-place write, so such a group's `update!` reads a copy of `u` taken on entry,
    into a buffer it allocates once for a `u` like `prob.u0`: it is then not safe to call
    concurrently. `a` and `b` may be `u` itself, but must not otherwise share memory with it.
  - `constant` holds the states whose time derivative is zero (`Dt(c) ~ 0` coefficient
    fields). Neither group writes them.
  - `algebraic` holds the states `prob.differential_vars` marks algebraic, such as PEC walls
    and other Dirichlet points. Neither group writes them, so a leapfrog holds them at their
    value, which is right for time-independent Dirichlet values only.

A row's time derivative is solved for from its residual, so for any `u`, setting
`du[states] = dv` for both groups and zero elsewhere makes `prob.f` vanish on every
differential row.

The groups 2-colour the coupling graph of the variables: `w` is coupled to `u` when `w`
appears in `Dt(u)`'s right hand side. Each coupled pair then straddles the two groups, as
the leapfrog needs; grouping by staggering instead would put a current that shares `E`'s
nodes in `E`'s group. For Maxwell's equations with a Drude current `J` and its integral
`G` the groups are `(E, G)` and `(H, J)`. Taking the variables in the order of their
equations, which follows the PDEs, the first of each connected component goes in the first
group. A coupling graph that is not bipartite throws an `ArgumentError`; `discretize`
instead falls back to grouping such a system by staggering.
"""
function staggered_groups(
        prob::DAEProblem; lossy = false, fuse_broadcasts = true, kwargs...
    )
    sys = prob.f.sys
    derivs = filter(!isnothing, map(_solve_time_derivative, get_eqs(sys)))
    owner = map(eq -> _parent_array(only(arguments(eq.lhs))), derivs)
    isconstant = map(eq -> eq.rhs === 0, derivs)
    states(eqs) = reduce(
        vcat, map(eq -> _state_indices(sys, only(arguments(eq.lhs))), eqs); init = Int[]
    )

    colour = _coupling_colours(derivs[.!isconstant], owner[.!isconstant])
    colour isa Dict || throw(
        ArgumentError(
            "The coupling graph of the variables is not bipartite: $(colour[1]) and $(colour[2]) are coupled through a cycle of odd length, so no two groups separate every coupled pair."
        )
    )

    groups = map((1, 2)) do c
        eqs = [
            eq.lhs ~ eq.rhs for (eq, k, v) in zip(derivs, isconstant, owner)
                if !k && colour[v] == c
        ]
        gsys = Setfield.@set sys.eqs = eqs
        f = ModelingToolkit.generate_rhs(gsys; expression = Val{false}, wrap_gfw = Val{true})
        update! = _group_update(sys, eqs, prob.u0; lossy, fuse_broadcasts, kwargs...)
        (; f, update!, states = states(eqs))
    end
    return (;
        groups, constant = states(derivs[isconstant]),
        algebraic = findall(!, prob.differential_vars),
    )
end

# `update!` for the group of equations `D(u[r]) ~ f` in `eqs`: per variable one in-place
# function over the variable's grid, compiled from an `ArrayMaker` whose regions are the
# equations' `r` and whose values are `u[r] + dt * f` (or `a[r] * u[r] + b[r] * f`), called
# on the variable's block of `u`. The `ArrayMaker` writes only its regions, so constant and
# algebraic states keep their values. A scalar variable's function writes its one value.
function _group_update(sys, eqs, u0; lossy, fuse_broadcasts, codegen_kwargs...)
    owner(eq) = _parent_array(only(arguments(eq.lhs)))
    # Without a race every region reads the elements of `u` it writes only at their own
    # index, so it may read `u` while writing it. With one, every region reads a copy of
    # `u` taken on entry. The unaliasing of fused code generation is no substitute: it
    # covers fused regions only, not scalar ones, and released Symbolics does not fuse.
    entry = _group_race(eqs) === nothing ? nothing : similar(u0)
    dvs = ModelingToolkitBase.flat_unknowns(sys)
    ps = ModelingToolkitBase.reorder_parameters(sys)
    T = SymbolicUtils.SymReal
    dt = SymbolicUtils.Sym{T}(:mol_dt; type = Real)
    updates = Tuple(
        map(unique(map(owner, eqs))) do v
            idx = SymbolicIndexingInterface.variable_index(sys, v)
            block = first(idx):last(idx)
            vec(collect(idx)) == block || throw(
                ArgumentError("The states of $v are not contiguous in the state vector.")
            )
            # a time-only state has no grid: its output and coefficients are 1-element vectors
            scalar = !is_array_valued(v)
            sh = scalar ? SymbolicUtils.ShapeVecT((1:1,)) : SymbolicUtils.shape(v)
            coef(name) = SymbolicUtils.Sym{T}(name; type = Array{Real, length(sh)}, shape = sh)
            ab = lossy ? (coef(:mol_a), coef(:mol_b)) : ()
            step(x, ar, rhs) = lossy ?
                _broadcast(+, _broadcast(*, ar[1], x), _broadcast(*, ar[2], rhs)) :
                _broadcast(+, x, _broadcast(*, dt, rhs))
            slice(c, r) = Symbolics.unwrap(Symbolics.wrap(c)[r...])
            if scalar
                eq = only(filter(eq -> isequal(owner(eq), v), eqs))
                maker = [step(v, map(c -> slice(c, 1), ab), eq.rhs)]
            else
                # An `ArrayMaker` this small is generated element by element, uncovered
                # elements included, so it is given the variable itself everywhere first.
                regions = length(v) <= 16 ? [collect(UnitRange{Int}, sh)] : Vector{UnitRange{Int}}[]
                values = length(v) <= 16 ? Any[v] : Any[]
                for eq in eqs
                    isequal(owner(eq), v) || continue
                    x = only(arguments(eq.lhs))
                    r = x === v ? collect(UnitRange{Int}, sh) : map(unwrap_const.(arguments(x)[2:end])) do i
                            UnitRange{Int}(i isa Integer ? (i:i) : i)
                    end
                    ar = map(c -> slice(c, r), ab)
                    # a pointwise equation writes `u[i]`, a scalar: its region is `u[i:i]`
                    xr = is_array_valued(x) ? x : slice(v, r)
                    push!(regions, r)
                    push!(values, step(xr, ar, eq.rhs))
                end
                maker = SymbolicUtils.ArrayMaker{T}(regions, values; shape = sh)
            end
            _, iip = ModelingToolkitBase.build_function_wrapper(
                sys, maker, dvs, ps..., ModelingToolkit.get_iv(sys), dt, ab...; p_start = 2,
                p_end = 1 + length(ps), u_arg = 1, n_param_buffers = length(ps),
                fuse_broadcasts, fuse_unalias = false, codegen_kwargs...
            )
            f! = ModelingToolkitBase.eval_or_rgf(iip; eval_module = @__MODULE__)
            (f!, block, size(idx))
        end
    )
    blockview(x, block, dims) = reshape(view(x, block), dims)
    return function update!(u, p, t, dt, a = nothing, b = nothing)
        u_entry = _entry_state(entry, u)
        foreach(updates) do (f!, block, dims)
            out = blockview(u, block, dims)
            lossy ?
                f!(out, u_entry, p, t, dt, blockview(a, block, dims), blockview(b, block, dims)) :
                f!(out, u_entry, p, t, dt)
        end
        return nothing
    end
end

# `u` as it is on entry to `update!`: `u` itself for a group without a race, else a copy,
# into `entry` when `u` is a CPU array of its element type and allocated otherwise, for a
# GPU array say.
_entry_state(::Nothing, u) = u
function _entry_state(
        entry::Array{T}, u::Union{Array{T}, SubArray{T, <:Any, <:Array}}
    ) where {T}
    return copyto!(entry, u)
end
_entry_state(entry, u) = copy(u)

# The first `(eq, x)` of the equations `eqs` of one group such that `eq` reads `x`, a slice
# of a variable the group writes other than the slice `eq` writes, compared by value; or
# `nothing`. An in-place update without such reads reads each state it writes only in the
# kernel that writes it, at the same element.
function _group_race(eqs)
    written = Set(map(eq -> _parent_array(only(arguments(eq.lhs))), eqs))
    function slice(x)
        v = _parent_array(x)
        return (v, x === v ? nothing : unwrap_const.(arguments(x)[2:end]))
    end
    for eq in eqs, x in Symbolics.get_variables(eq.rhs)
        _parent_array(x) in written || continue
        xs, ys = slice(x), slice(only(arguments(eq.lhs)))
        isequal(xs[1], ys[1]) && xs[2] == ys[2] || return (eq, x)
    end
    return nothing
end

# `(lhs = D(u[r]), rhs = f)`, with `f` the literal `0` for a constant, for an equation linear
# in its one time derivative `D(u[r])`, which MOL writes as sums of scalar multiples,
# broadcast over slices or, for a pointwise equation, of scalars; `nothing` for an
# algebraic equation. Not an `Equation`, which needs `f` to have
# the shape of `D(u[r])`.
function _solve_time_derivative(eq)
    coefs = Dict{Any, Any}()
    lhs = _split_time_derivative!(coefs, safe_unwrap(eq.lhs), 1)
    rhs = _split_time_derivative!(coefs, safe_unwrap(eq.rhs), -1)
    isempty(coefs) && return nothing
    length(coefs) == 1 || throw(
        ArgumentError(
            "$eq holds more than one time derivative, so it cannot be solved for one of them."
        )
    )
    (d, a), = coefs
    lhs = lhs === nothing || _iszero_broadcast(lhs) ? 0 : lhs
    rhs = rhs === nothing || _iszero_broadcast(rhs) ? 0 : rhs
    # the residual is `rhs - lhs - a * d`
    f = rhs === 0 ? (lhs === 0 ? 0 : _broadcast(*, -1, lhs)) :
        lhs === 0 ? rhs : _broadcast(-, rhs, lhs)
    return (lhs = d, rhs = isequal(a, 1) || f === 0 ? f : _broadcast(/, f, a))
end

# Return the part of `ex` free of time derivatives (`nothing` if there is none), and add `c`
# times the coefficient of each time derivative in `ex` to `coefs`.
function _split_time_derivative!(coefs, ex, c)
    _has_differential(ex) || return ex
    _iszero_broadcast(ex) && return nothing
    if operation(ex) isa Differential
        _iszero_broadcast(c) ||
            (coefs[ex] = haskey(coefs, ex) ? _broadcast(+, coefs[ex], c) : c)
        return nothing
    elseif (args = _operands(ex, +)) !== nothing
        kept = [_split_time_derivative!(coefs, x, c) for x in args]
        filter!(!isnothing, kept)
        return isempty(kept) ? nothing : length(kept) == 1 ? only(kept) : _broadcast(+, kept...)
    elseif (args = _operands(ex, *)) !== nothing
        i = findall(_has_differential, args)
        if length(i) == 1
            factors = args[setdiff(eachindex(args), i)]
            rest = _split_time_derivative!(coefs, args[only(i)], _broadcast(*, c, factors...))
            return rest === nothing ? nothing : _broadcast(*, factors..., rest)
        end
    end
    throw(ArgumentError("$ex is not linear in its time derivative."))
end

# The operands of `ex` if it applies `f`, elementwise or to scalars, else `nothing`.
function _operands(ex, f)
    _isbroadcast(ex, f) && return arguments(ex)[2:end]
    return iscall(ex) && operation(ex) === f ? arguments(ex) : nothing
end

function _isbroadcast(ex, f)
    return iscall(ex) && operation(ex) in (broadcast, mol_broadcast) &&
        unwrap_const(arguments(ex)[1]) === f
end

# MOL spells a zero array as a literal, as `0 .* x` or as `0 .+ 0 .* x`.
function _iszero_broadcast(ex)
    ex = unwrap_const(ex)
    ex isa Union{Number, AbstractArray{<:Number}} && return all(iszero, ex)
    _isbroadcast(ex, +) && return all(_iszero_broadcast, arguments(ex)[2:end])
    _isbroadcast(ex, *) && return any(_iszero_broadcast, arguments(ex)[2:end])
    return false
end

# `f.(xs...)`, spelled as `mol_broadcast`, when any of `xs` is an array, else `f(xs...)`
function _broadcast(f, xs...)
    any(is_array_valued, xs) || return f(unwrap_const.(xs)...)
    return array_noinline_broadcasts(broadcast(f, xs...))
end

_parent_array(x) = iscall(x) && operation(x) === getindex ? first(arguments(x)) : x

# Positions in the state vector of `x`, an unknown or a slice of one, in column-major order.
function _state_indices(sys, x)
    idx = SymbolicIndexingInterface.variable_index(sys, _parent_array(x))
    x === _parent_array(x) && return vec(collect(idx))
    return vec(collect(idx[unwrap_const.(arguments(x)[2:end])...]))
end
