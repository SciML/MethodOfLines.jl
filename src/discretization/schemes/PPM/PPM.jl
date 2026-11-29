function ppm_interp(Im2, Im1, II, Ip1, Ip2, udisc, dx::Number)
    u_m2 = udisc[Im2]
    u_m1 = udisc[Im1]
    u_0 = udisc[II]
    u_p1 = udisc[Ip1]
    u_p2 = udisc[Ip2]

    ap = (7 / 12) * (u_0 + u_p1) - (1 / 12) * (u_p2 + u_m1)
    am = (7 / 12) * (u_m1 + u_0) - (1 / 12) * (u_p1 + u_m2)
    return am, ap, u_0
end

"""
Corrects values between zone boundaries as per CW84 1.10
Slightly inefficient in the case that cond is true, because ifelse can't handle symbolic tuples very well
"""
function ppm_zone_boundary_correct(am, ap, a0)
    C1 = (ap - am) * (a0 - (am + ap) / 2)
    C2 = (ap - am)^2 / 6
    cond = sign(ap - a0) != sign(a0 - am)
    aL = ifelse(cond, a0, ifelse(C1 > C2, 3 * a0 - 2 * ap, am))
    aR = ifelse(cond, a0, ifelse(-C2 > C1, 3 * a0 - 2 * am, ap))
    return aL, aR
end

"""
Average of the limited parabola over the swept fraction of the cell,
with the stencil ordered in the direction of flow (Colella and Woodward, equations 1.11–1.13).
"""
function ppm_du(aL, aR, a0, courant)
    a6 = 6 * (a0 - (aL + aR) / 2)
    return aR - (courant / 2) * (aR - aL - (1 - 2 * courant / 3) * a6)
end

function ppm_face_trace(donor, offset, udisc, evolved, inflow, dx, courant)
    # The padding cells are extrapolated. Only the physical endpoint sets inflow.
    donor in evolved || return inflow
    upstream = donor - 2offset
    downstream = donor + 2offset
    upstream in evolved && downstream in evolved || return udisc[donor]

    am, ap, a0 = ppm_interp(upstream, donor - offset, donor, donor + offset, downstream, udisc, dx)
    left_average = udisc[donor - offset]
    right_average = udisc[donor + offset]
    # Limit shared interface values to the range of their adjacent cell averages.
    am = clamp(am, min(left_average, a0), max(left_average, a0))
    ap = clamp(ap, min(a0, right_average), max(a0, right_average))
    aL, aR = ppm_zone_boundary_correct(am, ap, a0)
    return ppm_du(aL, aR, a0, courant)
end

function ppm_axis(spacing, domain, x, approx_order)
    spacing = unwrap_const(safe_unwrap(spacing))
    spacing isa AbstractVector &&
        throw(ArgumentError("PPMScheme does not support explicit grid vectors for $x. Supply a uniform spacing or a point count."))
    lo, hi = float.(domain)
    lo, hi = promote(lo, hi)
    isfinite(lo) && isfinite(hi) && lo < hi ||
        throw(ArgumentError("PPMScheme requires a finite interval of positive length for $x."))

    n = if spacing isa Integer
        spacing
    else
        spacing isa Real && isfinite(spacing) && spacing > 0 ||
            throw(ArgumentError("PPMScheme requires positive uniform spacing for $x."))
        intervals = (hi - lo) / spacing
        # Allow roundoff in computing the interval count, then pin both grid endpoints.
        nearest = round(intervals)
        isapprox(intervals, nearest; rtol = 8 * eps(typeof(intervals)), atol = 0) &&
            1 <= nearest < typemax(Int) ||
            throw(ArgumentError("PPMScheme requires uniform spacing that divides the domain of $x within rounding tolerance."))
        Int(nearest) + 1
    end
    # The boundary extrapolation has width max(6, approx_order). At least two
    # more points are needed for the compiled ODE to eliminate the padding states.
    minimum_points = max(6, approx_order) + 2
    n >= minimum_points ||
        throw(ArgumentError("PPMScheme requires at least $minimum_points grid points for boundary extrapolation in $x."))
    return range(lo, hi; length = n)
end

function ppm(i, udisc, evolved, rightward, dx, courant)
    offset = rightward ? 1 : -1
    inflow = rightward ? first(udisc) : last(udisc)
    # Neighboring updates reconstruct their shared face from the same upstream cell.
    outgoing = ppm_face_trace(i, offset, udisc, evolved, inflow, dx, courant)
    incoming = ppm_face_trace(i - offset, offset, udisc, evolved, inflow, dx, courant)
    return (rightward ? outgoing - incoming : incoming - outgoing) / dx
end

function ppm_velocity(pde, u, x, t)
    residual = pde.lhs - pde.rhs
    if any(>(1), d_orders(x, [pde])) || any(>(1), d_orders(t, [pde]))
        throw(ArgumentError("PPMScheme supports only first-order derivatives in the PDE."))
    end
    derivative = Differential(x)(u)
    ax, remainder, space_linear = Symbolics.linear_expansion(residual, derivative)
    at, source, time_linear = Symbolics.linear_expansion(remainder, Differential(t)(u))
    ax = unwrap_const(safe_unwrap(ax))
    at = unwrap_const(safe_unwrap(at))
    if space_linear && time_linear && ax isa Real && at isa Real && isfinite(at) && !iszero(at)
        velocity = ax / at
        if isfinite(velocity) && !iszero(velocity)
            find_spatial_differential(source, (x, t)) === nothing ||
                throw(ArgumentError("PPMScheme requires first-order derivatives of the scalar field in the PDE."))
            return velocity
        end
    end
    throw(ArgumentError("PPMScheme requires a finite, nonzero constant advection velocity for $derivative in $pde. The velocity must be known at discretization time."))
end

function ppm_advection(pde, s, u, scheme)
    length(s.ū) == 1 ||
        throw(ArgumentError("PPMScheme requires a single scalar advection equation."))
    x = only(s.x̄)
    velocity = ppm_velocity(pde, u, x, s.time)
    dx = s.dxs[x]
    Cx = unwrap_const(safe_unwrap(scheme.Cx))
    courant = abs(Cx / dx)
    0 < courant <= 1 + 8 * eps(typeof(courant)) ||
        throw(ArgumentError("PPMScheme requires a Courant number abs(Cx)/dx in (0, 1] for $x, got $courant."))
    return Differential(x)(u), velocity > 0, dx, min(courant, one(courant))
end
