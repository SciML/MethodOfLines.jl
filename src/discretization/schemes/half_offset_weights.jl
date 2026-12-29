"""
A helper function to compute the coefficients of a derivative operator including the boundary coefficients in the half offset centered scheme. See table 2 in https://web.njit.edu/~jiang/math712/fornberg.pdf
"""
function CompleteHalfCenteredDifference(
        derivative_order::Int,
        approximation_order::Int,
        dx::T
    ) where {T <: Real}
    @assert approximation_order > 1 "approximation_order must be greater than 1."
    centered_stencil_length = approximation_order + 2 * Int(floor(derivative_order / 2)) +
        (approximation_order % 2)
    boundary_stencil_length = derivative_order + approximation_order
    endpoint = div(centered_stencil_length, 2)
    dummy_x = (1 - endpoint):endpoint
    left_boundary_x = 1:(boundary_stencil_length)
    right_boundary_x = reverse((-boundary_stencil_length):-1)

    boundary_point_count = div(centered_stencil_length, 2) # -1 due to the ghost point
    # ? Is fornberg valid when taking an x0 outside of the stencil i.e at the boundary?
    xoffset = range(1.5, length = boundary_point_count, step = 1.0)

    # Because it's a N x (N+2) operator, the last stencil on the sides are the [b,0,x,x,x,x] stencils, not the [0,x,x,x,x,x] stencils, since we're never solving for the derivative at the boundary point.
    #deriv_spots             = (-div(stencil_length,2)+1) : -1  # unused
    L_boundary_deriv_spots = xoffset[1:div(centered_stencil_length, 2)]

    stencil_coefs = convert(
        SVector{centered_stencil_length, T},
        (1 / dx^derivative_order) *
            calculate_weights(derivative_order, convert(T, 0.5), dummy_x)
    )
    # For each boundary point, for each tappoint in the half offset central difference stencil, we need to calculate the coefficients for the stencil.

    _low_boundary_coefs = [
        convert(
            SVector{boundary_stencil_length, T},
            (1 / dx^derivative_order) *
                calculate_weights(
                derivative_order, offset,
                left_boundary_x
            )
        )
            for offset in L_boundary_deriv_spots
    ]
    low_boundary_coefs = convert(SVector{boundary_point_count}, _low_boundary_coefs)

    _high_boundary_coefs = [
        reverse(stencil) * (-1)^derivative_order
            for stencil in low_boundary_coefs
    ]
    high_boundary_coefs = convert(SVector{boundary_point_count}, _high_boundary_coefs)
    # _high_boundary_coefs    = SVector{boundary_stencil_length, T}[convert(SVector{boundary_stencil_length, T}, (1/dx^derivative_order) * calculate_weights(derivative_order, oneunit(T)*x0, reverse(right_boundary_x))) for x0 in R_boundary_deriv_spots]

    offside = 0
    coefficients = nothing

    return DerivativeOperator{
        T, Nothing, false, T, typeof(stencil_coefs),
        typeof(low_boundary_coefs), typeof(high_boundary_coefs),
        typeof(coefficients), Nothing,
    }(
        derivative_order, approximation_order,
        dx, 1, centered_stencil_length,
        stencil_coefs,
        boundary_stencil_length,
        boundary_point_count,
        low_boundary_coefs,
        high_boundary_coefs, offside,
        coefficients, nothing
    )
end

function CompleteHalfCenteredDifference(
        derivative_order::Int,
        approximation_order::Int,
        x::T
    ) where {T <: AbstractVector{<:Real}}
    @assert approximation_order > 1 "approximation_order must be greater than 1."
    centered_stencil_length = approximation_order + 2 * Int(floor(derivative_order / 2)) +
        (approximation_order % 2)
    boundary_stencil_length = derivative_order + approximation_order
    endpoint = div(centered_stencil_length, 2)
    hx = [(x[i] + x[i + 1]) / 2 for i in 1:(length(x) - 1)]
    dx = [x[i + 1] - x[i] for i in 1:(length(x) - 1)]

    low_boundary_x = @view(x[1:boundary_stencil_length])
    high_boundary_x = @view(x[(end - boundary_stencil_length + 1):end])

    boundary_point_count = div(centered_stencil_length, 2) # -1 due to the ghost point
    # ? Is fornberg valid when taking an x0 outside of the stencil i.e at the boundary?

    L_boundary_deriv_spots = hx[1:div(centered_stencil_length, 2)]
    # Because it's a N x (N+2) operator, the last stencil on the sides are the [b,0,x,x,x,x] stencils, not the [0,x,x,x,x,x] stencils, since we're never solving for the derivative at the boundary point.
    #deriv_spots             = (-div(stencil_length,2)+1) : -1  # unused

    R_boundary_deriv_spots = hx[length(hx):-1:(length(hx) - div(centered_stencil_length, 2) + 1)]

    stencil_coefs = [
        convert(
            SVector{centered_stencil_length, eltype(x)},
            calculate_weights(
                derivative_order, hx[i],
                x[(i - endpoint + 1):(i + endpoint)]
            )
        )
            for i in (endpoint + 1):(length(x) - endpoint)
    ]
    # For each boundary point, for each tappoint in the half offset central difference stencil, we need to calculate the coefficients for the stencil.

    low_boundary_coefs = [
        convert(
            SVector{boundary_stencil_length, eltype(x)},
            calculate_weights(
                derivative_order, offset,
                low_boundary_x
            )
        )
            for offset in L_boundary_deriv_spots
    ]

    high_boundary_coefs = [
        convert(
            SVector{boundary_stencil_length, eltype(x)},
            calculate_weights(
                derivative_order, offset,
                high_boundary_x
            )
        )
            for offset in R_boundary_deriv_spots
    ]

    # _high_boundary_coefs    = SVector{boundary_stencil_length, T}[convert(SVector{boundary_stencil_length, T}, (1/dx^derivative_order) * calculate_weights(derivative_order, oneunit(T)*x0, reverse(right_boundary_x))) for x0 in R_boundary_deriv_spots]

    offside = 0
    coefficients = nothing

    return DerivativeOperator{
        eltype(x), Nothing, false, typeof(dx), typeof(stencil_coefs),
        typeof(low_boundary_coefs), typeof(high_boundary_coefs),
        typeof(coefficients), Nothing,
    }(
        derivative_order, approximation_order,
        dx, 1, centered_stencil_length,
        stencil_coefs,
        boundary_stencil_length,
        boundary_point_count,
        low_boundary_coefs,
        high_boundary_coefs, offside,
        coefficients, nothing
    )
end

function half_offset_operator_from_rows(dx, order, width, row)
    n = length(dx) + 1
    radius = min(width ÷ 2, n - 1)
    boundary_width = min(width, n)
    T = eltype(dx)
    center = SVector{width, T}[row(i, (i - radius + 1):(i + radius)) for i in (radius + 1):(n - radius)]
    low = SVector{boundary_width, T}[row(i, 1:boundary_width) for i in 1:radius]
    high = SVector{boundary_width, T}[row(n - i, (n - boundary_width + 1):n) for i in 1:radius]
    return DerivativeOperator{
        T, Nothing, false, typeof(dx), typeof(center), typeof(low),
        typeof(high), Nothing, Nothing,
    }(1, order, dx, 1, width, center, boundary_width, radius, low, high, 0, nothing, nothing)
end

function nonuniform_flux_correction(faces, steps)
    m = length(steps)
    band = 3
    m > band || return zeros(eltype(steps), 1, m), steps, 2
    squares = steps .^ 2 ./ 4
    target = cumsum(steps .* (dot(steps, squares) / sum(steps) .- squares))
    correction = zeros(eltype(steps), 2band + 1, m)
    for i in 1:(m - 1)
        start = clamp(i - 1, 1, m - band)
        taps = start:(start + band)
        for j in taps
            # A cubic divided difference gives a quadratic moment after
            # multiplication by the offset to the opposite face.
            weight = target[i] / prod(faces[j] - faces[k] for k in taps if k != j)
            correction[j - i + band + 1, i] += weight * (faces[j] - faces[i + 1])
            correction[j - i + band, i + 1] -= weight * (faces[j] - faces[i])
        end
    end
    # Strict diagonal dominance keeps the corrected flux map invertible.
    all(i -> sum(abs, view(correction, :, i)) < steps[i], 1:m) ||
        return zeros(eltype(steps), 1, m), steps, 2
    mass = copy(steps)
    for i in 1:m
        for j in max(1, i - band):min(m, i + band)
            mass[j] += correction[j - i + band + 1, i]
        end
        view(correction, :, i) ./= steps[i]
    end
    all(>(0), mass) && return correction, mass, 2band + 2
    return zeros(eltype(steps), 1, m), steps, 2
end

function nonuniform_nonlinlap_pair(nodes::AbstractVector, order::Int)
    dx = float.(diff(nodes))
    volumes = (dx[1:(end - 1)] .+ dx[2:end]) ./ 2
    scale = maximum(dx)
    steps = dx ./ scale
    correction, mass, width = if nodes == range(first(nodes), last(nodes); length = length(nodes))
        zeros(eltype(steps), 1, length(steps)), steps, 2
    else
        faces = [(nodes[i] - first(nodes)) / scale + steps[i] / 2 for i in eachindex(dx)]
        nonuniform_flux_correction(faces, steps)
    end
    band = size(correction, 1) ÷ 2
    function flux(i, j)
        1 <= i <= length(dx) && abs(j - i) <= band || return zero(eltype(dx))
        return (i == j) + correction[j - i + band + 1, i]
    end

    # With E the node-to-face difference and C the flux map, the two rows
    # implement G = Wface⁻¹ Cᵀ E and D = -Wnode⁻¹ Eᵀ C.
    gradient(i, taps) = [(flux(j - 1, i) - flux(j, i)) / (scale * mass[i]) for j in taps]
    divergence(i, taps) = [(flux(i + 1, j) - flux(i, j)) / volumes[i] for j in taps]
    return half_offset_operator_from_rows(dx, order, width, gradient),
        half_offset_operator_from_rows(volumes, order, width, divergence)
end
