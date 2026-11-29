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

function ppm_outflow_trace(Im2, Im1, II, Ip1, Ip2, udisc, dx, courant)
    am, ap, a0 = ppm_interp(Im2, Im1, II, Ip1, Ip2, udisc, dx)
    left_average = udisc[Im1]
    right_average = udisc[Ip1]
    # Limit shared interface values to the range of their adjacent cell averages.
    am = clamp(am, min(left_average, a0), max(left_average, a0))
    ap = clamp(ap, min(a0, right_average), max(a0, right_average))
    aL, aR = ppm_zone_boundary_correct(am, ap, a0)
    return ppm_du(aL, aR, a0, courant)
end

function ppm(II, s, rightward, bs, jx, u, dx, courant)
    j, x = jx
    axis = unitindex(ndims(u, s), j)
    I1 = rightward ? axis : -axis

    Im3 = bwrap(II - 3I1, bs, s, jx)
    Im2 = bwrap(II - 2I1, bs, s, jx)
    Im1 = bwrap(II - I1, bs, s, jx)
    Ip1 = bwrap(II + I1, bs, s, jx)
    Ip2 = bwrap(II + 2I1, bs, s, jx)
    n = length(s, x)
    all(I -> 1 <= I[j] <= n, (Im1, II, Ip1, Ip2)) || return nothing

    Im2 = 1 <= Im2[j] <= n ? Im2 : Im1
    Im3 = 1 <= Im3[j] <= n ? Im3 : Im2

    # Both cells sharing a face reconstruct the trace from the same upstream cell.
    udisc = s.discvars[u]
    outgoing = ppm_outflow_trace(Im2, Im1, II, Ip1, Ip2, udisc, dx, courant)
    incoming = ppm_outflow_trace(Im3, Im2, Im1, II, Ip1, udisc, dx, courant)
    return (rightward ? outgoing - incoming : incoming - outgoing) / dx
end

function ppm_advection(pde, s, eqvar, depvars, scheme)
    residual = pde.lhs - pde.rhs
    time_coefficient, _, time_linear = s.time === nothing ?
        (0, nothing, false) : Symbolics.linear_expansion(residual, Differential(s.time)(eqvar))
    at = unwrap_const(safe_unwrap(time_coefficient))
    Cx = unwrap_const(safe_unwrap(scheme.Cx))
    advection = Tuple[]
    for u in depvars, x in ivs(u, s)
        derivative = Differential(x)(u)
        a, _, linear = Symbolics.linear_expansion(residual, derivative)
        ax = unwrap_const(safe_unwrap(a))
        linear && ax isa Real && iszero(ax) && continue

        if linear && ax isa Real && time_linear && isequal(u, eqvar) && at isa Real && isfinite(at) && !iszero(at)
            velocity = ax / at
            if isfinite(velocity) && !iszero(velocity)
                courant = abs(Cx / s.dxs[x])
                0 < courant <= 1 ||
                    throw(ArgumentError("PPMScheme requires a Courant number abs(Cx)/dx in (0, 1] for $x, got $courant."))
                push!(advection, (x, velocity > 0, courant))
                continue
            end
        end
        throw(ArgumentError("PPMScheme requires a finite, nonzero constant advection velocity for $derivative in $pde. The velocity must be known at discretization time."))
    end
    return advection
end

function generate_PPM_rules(II, s, u, bcmap, indexmap, advection)
    return map(advection) do (x, rightward, courant)
        dx = s.dxs[x]
        bs = filter_interfaces(bcmap[operation(u)][x])
        (Differential(x))(u) => ppm(
            Idx(II, s, u, indexmap), s, rightward, bs, (x2i(s, u, x), x), u, dx, courant
        )
    end
end
