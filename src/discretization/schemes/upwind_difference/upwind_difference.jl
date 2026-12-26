# Whether the first gap of `x2`, which a forward stencil of the uniform axis `x` reaches across an
# upper interface, differs from the step of `x` (equal point counts on intervals of different length).
# Equal nominal spacings differ by at most the rounding of the endpoints (two units in the last place,
# shared over the cells of a step) or of the nodes (one and a half), capped at sqrt(eps) of the spacing;
# below that the uniform weights are kept bit for bit. Rounding to nearest reaches the bound only when
# every endpoint is a tie, so a difference of exactly the bound counts as distinct gaps.
function _upper_seam_gap_differs(s, x, x2)
    g, g2 = s.grid[x], s.grid[x2]
    stepped = s.dxs[x2] isa Number
    lo, hi = minmax(promote(s.dxs[x], stepped ? s.dxs[x2] : abs(g2[2] - g2[1]))...)
    rounding = if stepped
        scale = maximum(abs, promote(first(g), last(g), first(g2), last(g2)))
        2 * eps(float(scale)) / (min(length(g), length(g2)) - 1)
    else
        3 * eps(float(maximum(abs, promote(g[end - 1], g[end], g2[1], g2[2])))) / 2
    end
    return hi - lo >= min(rounding, sqrt(eps(float(typeof(hi)))) * hi)
end

# The axis across the upper interface that the forward stencil at `II` reaches, when its first gap
# differs from the step of `x`; otherwise `nothing`.
@inline function _upper_seam_partner(D, II, s, bs, jx)
    j, x = jx
    II[j] + D.stencil_length - 1 > length(s, x) || return nothing
    for b in bs
        isupper(b) && !isequal(b.x2, x) && return _upper_seam_gap_differs(s, x, b.x2) ? b.x2 : nothing
    end
    return nothing
end

# Weights at node `i0` of `x` for the taps `i0 + k`, those past the last node continuing onto `x2`.
# Offsets and weights are exact from the grid samples, so gaps of any sizes neither round taps together
# nor under- or overflow in the recurrence, and are rounded once. As in `calculate_weights`, the middle
# weight takes up the rounding of the sum. Nodes stored at one coordinate, and weights that are not
# representable, fall back to `uniform`, the weights of the step of `x`.
function _upper_seam_weights(order, s, x, x2, i0, taps, uniform)
    g, g2 = s.grid[x], s.grid[x2]
    n = length(g)
    q = Rational{BigInt}
    offsets = [
        i0 + k <= n ? q(g[i0 + k]) - q(g[i0]) : q(g[n]) - q(g[i0]) + q(g2[i0 + k - n + 1]) - q(g2[1])
            for k in taps
    ]
    T = float(promote_type(eltype(g), eltype(g2)))
    return something(_exact_offset_weights(order, T, offsets), uniform)
end

# Weights at offset zero from exact tap offsets, rounded once to `T`, the middle weight taking up the
# rounding of the sum as in `calculate_weights`. `nothing` where two taps share a node coordinate or a
# weight is not representable.
function _exact_offset_weights(order, ::Type{T}, offsets) where {T}
    allunique(offsets) || return nothing
    weights = T.(calculate_weights(order, zero(eltype(offsets)), offsets))
    weights[div(end, 2) + 1] -= sum(weights)
    return all(isfinite, weights) ? weights : nothing
end

@inline function _upwind_difference(
        D::DerivativeOperator{T, N, Wind, DX}, II, s, bs,
        ispositive, u, jx
    ) where {T, N, Wind, DX <: Number}
    j, x = jx
    I1 = unitindex(ndims(u, s), j)
    haslower, hasupper = haslowerupper(bs, x)
    if !ispositive
        if (II[j] > (length(s, x) - D.boundary_point_count)) & !hasupper
            weights = D.high_boundary_coefs[length(s, x) - II[j] + 1]
            offset = length(s, x) - II[j]
            Itap = [II + (i + offset) * I1 for i in (-D.boundary_stencil_length + 1):0]
        elseif hasupper && (x2 = _upper_seam_partner(D, II, s, bs, jx)) !== nothing
            taps = 0:(D.stencil_length - 1)
            Itap = [bwrap(II + i * I1, bs, s, jx) for i in taps]
            weights = _upper_seam_weights(D.derivative_order, s, x, x2, II[j], taps, D.stencil_coefs)
        else
            weights = D.stencil_coefs
            Itap = [bwrap(II + i * I1, bs, s, jx) for i in 0:(D.stencil_length - 1)]
        end
    else
        if (II[j] <= D.offside) & !haslower
            weights = D.low_boundary_coefs[II[j]]
            offset = 1 - II[j]
            Itap = [II + (i + offset) * I1 for i in 0:(D.boundary_stencil_length - 1)]
        else
            weights = D.stencil_coefs
            Itap = [bwrap(II + i * I1, bs, s, jx) for i in (-D.stencil_length + 1):0]
        end
    end
    return weights, Itap
end

# Independent variable for a stencil tap on the far side of an interface;
# returns b.x2 when I.A matches the coupled variable of boundary b, otherwise x.
@inline function _upwind_stencil_grid_iv(I::RefCartesianIndex, s, bs, j, x)
    if I.A !== nothing
        for b in bs
            if I.A === s.discvars[depvar(b.u2, s)]
                return b.x2
            end
        end
    end
    return x
end

# Domain length L for same-domain periodic interfaces (x ~ x); nothing for
# cross-domain joints (x1 ~ x2).
@inline function _upwind_stencil_periodic_length(s, bs, j, x)
    for b in bs
        if b isa InterfaceBoundary && isequal(b.x, x) && isequal(b.x2, x)
            g = s.grid[x]
            return g[end] - g[firstindex(g)]
        end
    end
    return nothing
end

# Physical coordinate of stencil tap I on the nonuniform grid, resolving
# RefCartesianIndex taps to the correct domain. When `raw_j` is supplied
# (index before bwrap), a same-domain periodic wrap is detected as
# tap_j != raw_j and the coordinate is shifted by ±L so Fornberg stencils
# stay monotone; bwrap also wraps raw_j == 1 (u[1] ~ u[end]), which a
# bounds test on raw_j alone would miss.
@inline function _upwind_stencil_coord(I, s, bs, j, x; raw_j = nothing)
    grid_iv = I isa RefCartesianIndex ? _upwind_stencil_grid_iv(I, s, bs, j, x) : x
    tap_j = I isa RefCartesianIndex ? I.I[j] : I[j]
    coord = s.grid[grid_iv][tap_j]
    if raw_j !== nothing && isequal(grid_iv, x) && tap_j != raw_j
        L = _upwind_stencil_periodic_length(s, bs, j, x)
        if L !== nothing
            coord += raw_j > tap_j ? L : -L
        end
    end
    return coord
end

# Index offsets of the one-sided upwind stencil along the derivative direction.
@inline function _nonuniform_upwind_stencil_offsets(D, ispositive)
    return if !ispositive
        0:(D.stencil_length - 1)
    else
        (-D.stencil_length + 1):0
    end
end

# True when the stencil leaves the domain or sits at a boundary point where
# the standard nonuniform upwind stencil does not apply.
@inline function _nonuniform_upwind_cross_domain_needed(
        D::DerivativeOperator, II, s, bs, ispositive, u, jx
    )
    length(bs) == 0 && return false
    j, x = jx
    I1 = unitindex(ndims(u, s), j)
    l = length(s, x)
    ij = II[j]
    offsets = _nonuniform_upwind_stencil_offsets(D, ispositive)
    is_crossing = any(
        i -> begin
            idx = (II + i * I1)[j]
            return idx < 1 || idx > l
        end, offsets
    )
    is_boundary_blindspot = ispositive ? ij == l : ij == 1
    return is_crossing || is_boundary_blindspot
end

# For a raw tap index `i` that wraps along `x`: the axis it lands on, the seam node on this grid and on
# that axis, and the node tapped. `nothing` for a tap on this grid.
@inline function _upwind_wrapped_tap(i, s, bs, x)
    n = length(s, x)
    1 < i <= n && return nothing
    for b in bs
        isupper(b) == (i > n) || continue
        g2 = s.grid[b.x2]
        isupper(b) && return b.x2, s.grid[x][n], g2[1], g2[i - n + 1]
        return b.x2, s.grid[x][1], g2[end], g2[i + length(g2) - 1]
    end
    return nothing
end

# Whether a wrapped tap lands on another axis whose seam node has a different coordinate.
_upwind_tap_jumps(tap, x) = tap !== nothing && !isequal(tap[1], x) && tap[2] != tap[3]

# Build (weights, Itap) for nonuniform upwind differencing at interfaces via
# bwrap and coordinate-based calculate_weights. Weights are calculated
# dynamically here, as this is the point where the specific variable's
# boundary map (bs) and cross-domain coordinates are naturally accessible.
@inline function _nonuniform_upwind_interface_difference(
        D::DerivativeOperator{T, N, Wind, DX}, II, s, bs,
        ispositive, u, jx
    ) where {T, N, Wind, DX <: AbstractVector}
    j, x = jx
    I1 = unitindex(ndims(u, s), j)
    offsets = _nonuniform_upwind_stencil_offsets(D, ispositive)
    raw_js = [(II + offsets[k] * I1)[j] for k in eachindex(offsets)]
    Itap = [bwrap(II + offsets[k] * I1, bs, s, jx) for k in eachindex(offsets)]
    for It in Itap
        iv = It isa RefCartesianIndex ? _upwind_stencil_grid_iv(It, s, bs, j, x) : x
        if !(1 <= It[j] <= length(s, iv))
            throw(ArgumentError("The upwind stencil for $u along $x extends past a non-interface boundary on a nonuniform grid. Stencils wider than first order upwind (higher approximation or derivative orders) are not yet supported with nonuniform interface boundaries."))
        end
    end
    x0 = _upwind_stencil_coord(II, s, bs, j, x)
    wrapped = [_upwind_wrapped_tap(i, s, bs, x) for i in raw_js]
    if any(tap -> _upwind_tap_jumps(tap, x), wrapped)
        # Exact offsets from the gaps within each grid: in floating point a translated tap can round
        # onto the seam node or onto its neighbour.
        q = Rational{BigInt}
        offsets = map(raw_js, wrapped) do i, tap
            tap === nothing && return q(s.grid[x][i]) - q(x0)
            _, seam, seam2, node = tap
            return q(seam) - q(x0) + q(node) - q(seam2)
        end
        weights = _exact_offset_weights(D.derivative_order, float(typeof(x0)), offsets)
        weights === nothing || return weights, Itap
    end
    coords = [
        _upwind_stencil_coord(Itap[k], s, bs, j, x; raw_j = raw_js[k]) for k in eachindex(Itap)
    ]
    weights = calculate_weights(D.derivative_order, x0, coords)
    return weights, Itap
end

@inline function _upwind_difference(
        D::DerivativeOperator{T, N, Wind, DX}, II, s, bs,
        ispositive, u, jx
    ) where {T, N, Wind, DX <: AbstractVector}
    j, x = jx
    I1 = unitindex(ndims(u, s), j)
    if _nonuniform_upwind_cross_domain_needed(D, II, s, bs, ispositive, u, jx)
        return _nonuniform_upwind_interface_difference(D, II, s, bs, ispositive, u, jx)
    end
    if !ispositive
        @assert D.offside == 0

        if (II[j] > (length(s, x) - D.boundary_point_count))
            weights = D.high_boundary_coefs[length(s, x) - II[j] + 1]
            offset = length(s, x) - II[j]
            Itap = [II + (i + offset) * I1 for i in (-D.boundary_stencil_length + 1):0]
        else
            weights = D.stencil_coefs[II[j]]
            Itap = [II + i * I1 for i in 0:(D.stencil_length - 1)]
        end
    else
        if (II[j] <= D.offside)
            weights = D.low_boundary_coefs[II[j]]
            offset = 1 - II[j]
            Itap = [II + (i + offset) * I1 for i in 0:(D.boundary_stencil_length - 1)]
        else
            weights = D.stencil_coefs[II[j] - D.offside]
            Itap = [II + i * I1 for i in (-D.stencil_length + 1):0]
        end
    end
    return weights, Itap
end

"""
# upwind_difference
Generate a finite difference expression in `u` using the upwind difference at point `II::CartesianIndex`
in the direction of `x`
"""
function upwind_difference(
        d::Int, II::CartesianIndex, s::DiscreteSpace,
        bs, derivweights, jx, u, ufunc, ispositive
    )
    j, x = jx
    # return if this is an ODE
    ndims(u, s) == 0 && return 0
    D = !ispositive ? derivweights.windmap[1][Differential(x)^d] :
        derivweights.windmap[2][Differential(x)^d]
    #@show D.stencil_coefs, D.stencil_length, D.boundary_stencil_length, D.boundary_point_count
    # unit index in direction of the derivative
    weights, Itap = _upwind_difference(D, II, s, bs, ispositive, u, jx)
    return sym_dot(weights, ufunc(u, Itap, x))
end

function upwind_difference(
        expr, d::Int, II::CartesianIndex, s::DiscreteSpace, bs,
        depvars, derivweights, (j, x), u, central_ufunc, indexmap
    )
    # TODO: Allow derivatives in expr
    expr = substitute(
        expr, Dict(valmaps(s, u, depvars, Idx(II, s, depvar(u, s), indexmap), indexmap))
    )
    return ifelse(
        expr > 0,
        expr *
            upwind_difference(d, II, s, bs, derivweights, (j, x), u, central_ufunc, true),
        expr *
            upwind_difference(d, II, s, bs, derivweights, (j, x), u, central_ufunc, false)
    )
end

@inline function generate_winding_rules(
        II::CartesianIndex, s::DiscreteSpace, depvars,
        derivweights::DifferentialDiscretizer, bcmap, indexmap, terms; skip = []
    )
    wind_ufunc(v, I, x) = s.discvars[v][I]
    # for all independent variables and dependant variables
    rules = safe_vcat(#Catch multiplication
        reduce(
            safe_vcat,
            [
                reduce(
                    safe_vcat,
                    [
                        [
                            @rule *(
                                ~~a,
                                $(Differential(x)^d)(u),
                                ~~b
                            ) => upwind_difference(
                                *(~a..., ~b...), d, Idx(II, s, u, indexmap), s,
                                filter_interfaces(bcmap[operation(u)][x]), depvars,
                                derivweights, (x2i(s, u, x), x), u, wind_ufunc, indexmap
                            )
                                for d in (
                                    let orders = derivweights.orders[x]
                                        setdiff(orders[isodd.(orders)], skip)
                                end
                                )
                        ] for x in ivs(u, s)
                    ],
                    init = []
                ) for u in depvars
            ],
            init = []
        ),

        #Catch division and multiplication, see issue #1
        reduce(
            safe_vcat,
            [
                reduce(
                    safe_vcat,
                    [
                        [
                            @rule /(
                                *(~~a, $(Differential(x)^d)(u), ~~b),
                                ~c
                            ) => upwind_difference(
                                *(~a..., ~b...) / ~c, d, Idx(II, s, u, indexmap), s,
                                filter_interfaces(bcmap[operation(u)][x]), depvars,
                                derivweights, (x2i(s, u, x), x), u, wind_ufunc, indexmap
                            )
                                for d in (
                                    let orders = derivweights.orders[x]
                                        setdiff(orders[isodd.(orders)], skip)
                                end
                                )
                        ] for x in ivs(u, s)
                    ],
                    init = []
                ) for u in depvars
            ],
            init = []
        )
    )

    wind_rules = []

    # wind_exprs = []
    for t in terms
        for r in rules
            if r(t) !== nothing
                push!(wind_rules, t => r(t))
            end
        end
    end

    return safe_vcat(
        wind_rules,
        vec(
            mapreduce(safe_vcat, depvars, init = []) do u
                mapreduce(safe_vcat, ivs(u, s), init = []) do x
                    j = x2i(s, u, x)
                    let orders = setdiff(derivweights.orders[x], skip)
                        oddorders = orders[isodd.(orders)]
                        # for all odd orders
                        if length(oddorders) > 0
                            map(oddorders) do d
                                (Differential(x)^d)(u) => upwind_difference(
                                    d, Idx(II, s, u, indexmap), s,
                                    filter_interfaces(bcmap[operation(u)][x]),
                                    derivweights, (j, x), u, wind_ufunc, true
                                )
                            end
                        else
                            []
                        end
                    end
                end
            end
        )
    )
end
