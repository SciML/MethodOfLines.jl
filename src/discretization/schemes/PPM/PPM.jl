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

# The center-aligned end nodes represent half cells clipped by the physical
# endpoints. Widths and center distances here are in units of dx.
ppm_cell_width(i, n) = i == 1 || i == n ? 0.5 : 1.0

function ppm_slope(donor, offset, udisc, inflow)
    n = length(udisc)
    prev, next = donor - offset, donor + offset
    u0 = udisc[donor]
    backward = if checkbounds(Bool, udisc, prev)
        (u0 - udisc[prev]) / ((ppm_cell_width(donor, n) + ppm_cell_width(prev, n)) / 2)
    else
        (u0 - inflow) / (ppm_cell_width(donor, n) / 2)
    end
    forward = if checkbounds(Bool, udisc, next)
        (udisc[next] - u0) / ((ppm_cell_width(donor, n) + ppm_cell_width(next, n)) / 2)
    else
        # Limit the one-sided reconstruction using the next upstream slope.
        (udisc[prev] - udisc[prev - offset]) / ((ppm_cell_width(prev, n) + ppm_cell_width(prev - offset, n)) / 2)
    end
    slope = ifelse(sign(backward) == sign(forward), sign(backward) * min(abs(backward), abs(forward)), 0)
    if !checkbounds(Bool, udisc, next)
        # Keep one-sign data one-sign throughout the outflow half cell.
        lower = min(u0, udisc[prev], udisc[prev - offset])
        upper = max(u0, udisc[prev], udisc[prev - offset])
        bound = 2 * abs(u0) / ppm_cell_width(donor, n)
        return ifelse(sign(lower) * sign(upper) >= 0, clamp(slope, -bound, bound), slope)
    end
    return slope
end

function ppm_face_trace(donor, offset, udisc, inflow, dx, fraction)
    n = length(udisc)
    fraction == 1 && return udisc[donor]
    upstream = donor - 2offset
    downstream = donor + 2offset
    if min(upstream, downstream) <= 1 || max(upstream, downstream) >= n
        # The uniform PPM stencil needs five full cells. Use an affine-preserving
        # limited linear reconstruction on the physical cells near either end.
        width = ppm_cell_width(donor, n)
        return udisc[donor] + width * (1 - fraction) / 2 * ppm_slope(donor, offset, udisc, inflow)
    end

    am, ap, a0 = ppm_interp(upstream, donor - offset, donor, donor + offset, downstream, udisc, dx)
    left_average = udisc[donor - offset]
    right_average = udisc[donor + offset]
    # Limit shared interface values to the range of their adjacent cell averages.
    am = clamp(am, min(left_average, a0), max(left_average, a0))
    ap = clamp(ap, min(a0, right_average), max(a0, right_average))
    aL, aR = ppm_zone_boundary_correct(am, ap, a0)
    return ppm_du(aL, aR, a0, fraction)
end

function ppm_face_sweep(donor, offset, udisc, inflow, dx, courant)
    checkbounds(Bool, udisc, donor) || return courant * inflow(courant)
    width = ppm_cell_width(donor, length(udisc))
    swept = min(width, courant)
    amount = swept * ppm_face_trace(donor, offset, udisc, inflow(0), dx, swept / width)
    remaining = courant - swept
    iszero(remaining) && return amount

    # The sweep can cross a half cell and take the rest from the next full
    # upstream cell, or from the prescribed boundary if it reaches inflow.
    prev = donor - offset
    trace = if checkbounds(Bool, udisc, prev)
        ppm_face_trace(prev, offset, udisc, inflow(0), dx, remaining)
    else
        inflow(remaining)
    end
    return amount + remaining * trace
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
        rtol = 8 * max(eps(typeof(intervals)), eps(typeof(float(spacing))))
        isapprox(intervals, nearest; rtol, atol = 0) &&
            1 <= nearest < typemax(Int) ||
            throw(ArgumentError("PPMScheme requires uniform spacing that divides the domain of $x within rounding tolerance."))
        Int(nearest) + 1
    end
    minimum_points = max(6, approx_order) + 2
    n >= minimum_points ||
        throw(ArgumentError("PPMScheme requires at least $minimum_points grid points in $x."))
    return range(lo, hi; length = n)
end

function ppm_inflow(boundaries, u, rightward)
    inlet = filter(b -> isupper(b) != rightward, boundaries)
    message = "PPMScheme requires one prescribed Dirichlet condition at the inflow boundary."
    length(inlet) == 1 || throw(ArgumentError(message))
    bc = only(inlet)
    bc.order == 0 || throw(ArgumentError(message))
    coefficient, remainder, linear = Symbolics.linear_expansion(bc.eq.lhs - bc.eq.rhs, bc.u)
    linear && !isequal(unwrap_const(safe_unwrap(coefficient)), 0) || throw(ArgumentError(message))
    value = -remainder / coefficient
    isempty(get_depvars(value, [operation(u)])) || throw(ArgumentError(message))
    return bc.u, value
end

function ppm_discretize!(disc_state, pde, eqvar, bcmap, depvars, s, derivweights, indexmap)
    derivative, velocity, dx, courant = ppm_advection(pde, s, eqvar, derivweights.advection_scheme)
    rightward = velocity > 0
    offset = rightward ? 1 : -1
    x = only(s.x̄)
    inlet, value = ppm_inflow(bcmap[operation(eqvar)][x], eqvar, rightward)
    # Midpoint time quadrature over the part of the step that enters at inflow.
    inflow(fraction) = iszero(fraction) ? value : pde_substitute(value, Dict(s.time => s.time + fraction * dx / (2 * abs(velocity))))

    udisc = s.discvars[eqvar]
    n = length(udisc)
    # Build each physical face once. The same amount leaves one cell and enters
    # the next. There are no algebraic boundary or extrapolation states.
    faces = [
        ppm_face_sweep(rightward ? j : j + 1, offset, udisc, inflow, dx, courant)
            for j in 0:n
    ]
    eqs = map(1:n) do i
        dudx = (faces[i + 1] - faces[i]) / (courant * dx * ppm_cell_width(i, n))
        center = ppm_cell_center(s.grid[x], dx, i)
        discretize_equation_at_point(
            CartesianIndex(i), s, depvars, pde, derivweights, bcmap, eqvar, indexmap, ();
            extra_rules = [derivative => dudx, inlet => value, x => center]
        )
    end
    check_no_spatial_differentials(eqs, pde, s)
    return vcat!(disc_state.eqs, map(array_noinline_broadcasts, eqs))
end

function ppm_cell_center(grid, dx, i)
    i == firstindex(grid) && return first(grid) + dx / 4
    i == lastindex(grid) && return last(grid) - dx / 4
    return grid[i]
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
    return Differential(x)(u), velocity, dx, min(courant, one(courant))
end
