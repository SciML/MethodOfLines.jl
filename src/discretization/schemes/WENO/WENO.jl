"""
Implements the WENO scheme of Jiang and Shu.
Specified in https://repository.library.brown.edu/studio/item/bdr:297524/PDF/ (Page 8-9)
Implementation *heavily* inspired by https://github.com/ranocha/HyperbolicDiffEq.jl/blob/84c2d882e0c8956457c7d662bf7f18e3c27cfa3d/src/finite_volumes/weno_jiang_shu.jl by H. Ranocha.
"""
Base.@propagate_inbounds @inline function weno_uniform_faces(u, ε)
    u_m2 = u[1]
    u_m1 = u[2]
    u_0 = u[3]
    u_p1 = u[4]
    u_p2 = u[5]

    γm1 = 1 / 10
    γm2 = 3 / 5
    γm3 = 3 / 10

    β1 = 13 * (u_0 - 2 * u_p1 + u_p2)^2 / 12 + (3 * u_0 - 4 * u_p1 + u_p2)^2 / 4
    β2 = 13 * (u_m1 - 2 * u_0 + u_p1)^2 / 12 + (u_m1 - u_p1)^2 / 4
    β3 = 13 * (u_m2 - 2 * u_m1 + u_0)^2 / 12 + (u_m2 - 4 * u_m1 + 3 * u_0)^2 / 4

    ωm1 = γm1 / (ε + β1)^2
    ωm2 = γm2 / (ε + β2)^2
    ωm3 = γm3 / (ε + β3)^2

    wm_denom = ωm1 + ωm2 + ωm3
    wm1 = ωm1 / wm_denom
    wm2 = ωm2 / wm_denom
    wm3 = ωm3 / wm_denom

    γp1 = 3 / 10
    γp2 = 3 / 5
    γp3 = 1 / 10

    ωp1 = γp1 / (ε + β1)^2
    ωp2 = γp2 / (ε + β2)^2
    ωp3 = γp3 / (ε + β3)^2

    wp_denom = ωp1 + ωp2 + ωp3
    wp1 = ωp1 / wp_denom
    wp2 = ωp2 / wp_denom
    wp3 = ωp3 / wp_denom

    hm1 = (11 * u_0 - 7 * u_p1 + 2 * u_p2) / 6
    hm2 = (5 * u_0 - u_p1 + 2 * u_m1) / 6
    hm3 = (2 * u_0 + 5 * u_m1 - u_m2) / 6

    hp1 = (2 * u_0 + 5 * u_p1 - u_p2) / 6
    hp2 = (5 * u_0 + 2 * u_p1 - u_m1) / 6
    hp3 = (11 * u_0 - 7 * u_m1 + 2 * u_m2) / 6

    hp = wp1 * hp1 + wp2 * hp2 + wp3 * hp3
    hm = wm1 * hm1 + wm2 * hm2 + wm3 * hm3

    return hp, hm
end

Base.@propagate_inbounds @inline function weno_f_uniform(u, p, t, x, dx::Real)
    hp, hm = weno_uniform_faces(u, p[1])
    return (hp - hm) / dx
end

Base.@propagate_inbounds @inline function weno_f(u, p, t, x, dx::Real)
    return weno_f_uniform(u, p, t, x, dx)
end

Base.@propagate_inbounds @inline function weno_f(u, p, t, x, dx::AbstractVector)
    return weno_f_nonuniform(u, p, t, x, dx)
end

@noinline function weno_f(u, p, t, x, dx)
    throw(
        ArgumentError(
            "WENO expects dx to be a scalar (uniform) or AbstractVector (non-uniform); got $(typeof(dx))."
        )
    )
end

"""
    WENOScheme(; epsilon = 1.0e-6)

Jiang-Shu WENO-5 advection scheme for uniform and non-uniform grids.

## Keyword Arguments
- `epsilon`: A quantity used to prevent vanishing denominators in the scheme, defaults to `1e-6`. More sensitive problems will benefit from a smaller value. It is defined as a functional scheme.
"""
function WENOScheme(; epsilon = 1.0e-6)
    lower = WENONonUniformBoundary[WENONonUniformBoundary{1}(), WENONonUniformBoundary{2}()]
    upper = WENONonUniformBoundary[WENONonUniformBoundary{5}(), WENONonUniformBoundary{4}()]
    return FunctionalScheme{5, 5}(
        weno_f, lower, upper, true, [epsilon], name = "WENO"
    )
end

# extent dispatch keys on typeof(lower): must stay Vector{<:WENONonUniformBoundary}.
# Replacing lower/upper with nothing restores 2-arg extent=0 and breaks uniform routing.
const _WENOBoundaryVec = AbstractVector{<:WENONonUniformBoundary}
extent(::FunctionalScheme{<:Any, <:_WENOBoundaryVec}, dorder, dx::Number) = 2
extent(::FunctionalScheme{<:Any, <:_WENOBoundaryVec}, dorder, dx::AbstractVector) = 0

# Coefficient split used by array-form discretization on nonuniform grids; kernels in
# nonuniform_weno.jl.
function array_scheme_split(::FunctionalScheme{typeof(weno_f)})
    return (coeffs = weno_nu_coeffs, apply = weno_nu_apply, nslots = WENO_NU_NSLOTS)
end

# Uniform WENO has a wall derivative at the second and penultimate nodes.
# Two Dirichlet walls supply the endpoint samples, including edge-grid ghosts.
function uniform_weno_dirichlet_axis(s, u, x, bcmap)
    s.dxs[x] isa Real && length(s, x) >= 7 || return false
    bs = bcmap[operation(u)][x]
    return length(bs) == 2 &&
        any(b -> b isa LowerBoundary && b.order == 0, bs) &&
        any(b -> b isa UpperBoundary && b.order == 0, bs)
end

# Reconstruct a left-biased state at i + 1/2. Each face uses the same samples
# from either incident interior node. The wall formulas reconstruct cubic cell averages.
function weno_left_face(sample, i, n, epsilon)
    if i == 1
        return (3sample(1) + 13sample(2) - 5sample(3) + sample(4)) / 12
    elseif i == 2
        return (-sample(1) + 7sample(2) + 7sample(3) - sample(4)) / 12
    elseif i == n - 1
        return (sample(n - 3) - 5sample(n - 2) + 13sample(n - 1) + 3sample(n)) / 12
    end
    return first(weno_uniform_faces(ntuple(j -> sample(i + j - 3), 5), epsilon))
end

function weno_product_difference(taps, i, n, epsilon, reflected)
    sample(k) = taps[k + 4 - i]
    if reflected
        reflect(k) = sample(n + 1 - k)
        j = n + 1 - i
        return weno_left_face(reflect, j - 1, n, epsilon) - weno_left_face(reflect, j, n, epsilon)
    end
    return weno_left_face(sample, i, n, epsilon) - weno_left_face(sample, i - 1, n, epsilon)
end

# Keep the stencil a scalar call so slice lowering broadcasts it without expanding
# the four WENO face expressions into every equation of the boundary frame.
@noinline function weno_product_stencil(
        coefficient, orientation::Int, i::Int, n::Int, dx, epsilon,
        u1, u2, u3, u4, u5, u6, u7
    )
    taps = (u1, u2, u3, u4, u5, u6, u7)
    return coefficient * weno_product_difference(taps, i, n, epsilon, orientation * coefficient < 0) / dx
end

Symbolics.@register_derivative weno_product_stencil(args...) I begin
    Nargs == 13 || return nothing
    I in (2, 3, 4) && return nothing
    orientation, i, n = unwrap_const(args[2]), unwrap_const(args[3]), unwrap_const(args[4])
    orientation isa Int && i isa Int && n isa Int || return nothing

    # Clipped wall taps can refer to the same state. Differentiate one argument
    # at a time so Symbolics applies the chain rule to each occurrence.
    slot = Symbolics.variable(gensym(:weno_arg))
    coefficient = I == 1 ? slot : Num(args[1])
    dx = I == 5 ? slot : Num(args[5])
    epsilon = I == 6 ? slot : Num(args[6])
    taps = ntuple(k -> k + 6 == I ? slot : Num(args[k + 6]), 7)
    forward = coefficient * weno_product_difference(taps, i, n, epsilon, false) / dx
    backward = coefficient * weno_product_difference(taps, i, n, epsilon, true) / dx
    derivative = ifelse(
        orientation * Num(args[1]) < 0,
        Symbolics.derivative(backward, slot),
        Symbolics.derivative(forward, slot)
    )
    return Symbolics.unwrap(substitute(derivative, Dict(slot => Num(args[I]))))
end

SymbolicUtils.promote_symtype(::typeof(weno_product_stencil), ::Vararg{Type, 13}) = Real
function SymbolicUtils.promote_shape(::typeof(weno_product_stencil), ::Vararg{SymbolicUtils.ShapeT, 13})
    return SymbolicUtils.ShapeVecT()
end

function weno_product_stencil(
        coefficient::SymbolicUtils.BasicSymbolic{SymbolicUtils.SymReal},
        orientation::Int, i::Int, n::Int, dx, epsilon, u1, u2, u3, u4, u5, u6, u7
    )
    return term(
        weno_product_stencil, coefficient, orientation, i, n, dx, epsilon,
        u1, u2, u3, u4, u5, u6, u7
    )
end

struct WENOProductMatch{T}
    x::T
    a::T
    key::T
    sign::Int
    orientation::Int
end

weno_product_matches(pde, s, u, bcmap, scheme, approx_order) = ()

# Match additive terms ±a*Dx(u) with a co-located field a and a unit time derivative.
function weno_product_matches(pde, s, u, bcmap, scheme::FunctionalScheme{typeof(weno_f)}, approx_order)
    matches = WENOProductMatch{typeof(u)}[]
    grid_type = get_grid_type(s)
    (
        grid_type <: CenterAlignedGrid ||
            (grid_type <: EdgeAlignedGrid && approx_order <= 4)
    ) &&
        s.time !== nothing || return matches
    # A custom FunctionalScheme can share the interior callable.
    scheme.interior_points == scheme.boundary_points == 5 && scheme.is_nonuniform &&
        length(scheme.ps) == 1 && scheme.lower isa _WENOBoundaryVec &&
        scheme.upper isa _WENOBoundaryVec && length(scheme.lower) == length(scheme.upper) == 2 &&
        scheme.lower[1] isa WENONonUniformBoundary{1} && scheme.lower[2] isa WENONonUniformBoundary{2} &&
        scheme.upper[1] isa WENONonUniformBoundary{5} && scheme.upper[2] isa WENONonUniformBoundary{4} ||
        return matches
    axes = ivs(u, s)
    isempty(axes) && return matches
    all(x -> uniform_weno_dirichlet_axis(s, u, x, bcmap), axes) || return matches
    dt = Differential(s.time)(Num(u))
    timecoef, rest, linear = Symbolics.linear_expansion(Num(pde.lhs - pde.rhs), dt)
    linear || return matches
    timecoef = Symbolics.value(timecoef)
    (timecoef isa Real && abs(timecoef) == 1) || return matches
    # Eliminating a coupled time derivative can reverse the wind of this row.
    SymbolicUtils.query(Base.Fix2(_is_time_derivative, safe_unwrap(s.time)), safe_unwrap(rest)) &&
        return matches

    additive_terms(side) = iscall(side) && operation(side) === (+) ? arguments(side) : (side,)
    lhs, rhs = additive_terms(pde.lhs), additive_terms(pde.rhs)
    for x in axes, a in s.ū
        isequal(arguments(a), arguments(u)) || continue
        product = Num(a) * Differential(x)(Num(u))
        for sign in (1, -1)
            key = safe_unwrap(sign * product)
            for (terms, other, side_sign) in ((lhs, rhs, 1), (rhs, lhs, -1))
                any(isequal(key), terms) || continue
                # The replacement is recursive. Preserve any embedded occurrence.
                rule = key => nothing
                any(t -> !isequal(t, key) && subsmatch(t, rule), terms) && continue
                any(t -> subsmatch(t, rule), other) && continue
                push!(matches, WENOProductMatch(x, a, key, sign, Int(timecoef) * side_sign))
            end
        end
    end
    isempty(matches) && return matches
    unmatched = [term => 0 for side in (lhs, rhs) for term in side if !any(m -> isequal(m.key, term), matches)]
    # Shrinking the WENO padding would also move unmatched first derivatives
    # onto the wall rows. Keep the original padding on any such axis.
    for x in axes
        any(m -> isequal(m.x, x), matches) || continue
        if 1 in d_orders(x, unmatched)
            filter!(m -> !isequal(m.x, x), matches)
        end
    end
    return matches
end

function weno_product_point_rules(matches, s, u, II, scheme)
    isempty(matches) && return Pair[]
    return map(matches) do m
        j = x2i(s, u, m.x)
        n, i = length(s, m.x), II[j]
        step = unitindex(ndims(u, s), j)
        taps = ntuple(7) do k
            index = clamp(i + k - 4, 1, n)
            safe_unwrap(s.discvars[u][II + (index - i) * step])
        end
        coefficient = safe_unwrap(m.sign * Num(s.discvars[m.a][II]))
        m.key => weno_product_stencil(coefficient, m.orientation, i, n, s.dxs[m.x], scheme.ps[1], taps...)
    end
end

function weno_product_array_rules(matches, s, u, ranges, indexmap, scheme)
    isempty(matches) && return Pair[]
    return map(matches) do m
        taps = ntuple(7) do k
            array_slice(u, s, ranges, indexmap; shiftx = m.x, offset = k - 4)
        end
        coefficient = broadcast(*, m.sign, array_slice(m.a, s, ranges, indexmap))
        m.key => broadcast(
            weno_product_stencil, coefficient, m.orientation, 4, 7, s.dxs[m.x], scheme.ps[1], taps...
        )
    end
end
