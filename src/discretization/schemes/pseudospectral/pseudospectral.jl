# Pseudospectral discretization: grids, differentiation matrices and the pointwise
# collocation rules.
#
# A spectral differentiation matrix is used in place of the finite difference
# stencils. Each row of the matrix is the full-width stencil for one grid
# point, so the same `central_difference`/`sym_dot` machinery as the finite
# difference path applies: the taps of an interior point are simply all the
# collocation points of the direction. The pointwise rules here are the fallback
# for the slice form in `discretization/pseudospectral_discretize.jl`.
#
# For a periodic (Fourier) direction the grid holds `N + 1` points for `N`
# distinct equispaced collocation points - the first and last grid points are
# the same physical node. `rowmap` folds the duplicated endpoint back to the
# first distinct point and `taps` runs over the distinct points `2:n` only, so
# the algebraic boundary unknown `u[1]` (pinned by `u[1] ~ u[end]`) is never
# tapped and never counted twice.

"""
    SpectralDerivativeOperator

Dense differentiation matrix acting along one independent variable. `mat[i, :]`
is the differentiation row for matrix-index `i`; `rowmap[g]` maps grid index
`g` to its matrix row; `taps` lists the grid indices the columns act on. `fast`
is an operator equivalent to `mat` over the whole direction that the array form
prefers (an FFT operator, see [`fast_spectral_operator`](@ref)), or `nothing`.
"""
struct SpectralDerivativeOperator{T <: Real, M <: AbstractMatrix{T}, F}
    derivative_order::Int
    mat::M
    taps::Vector{Int}
    rowmap::Vector{Int}
    fast::F
end

"""
    fast_spectral_operator(spec, grid, d, mat)

An operator applying the order-`d` derivative over the whole direction with FFTs,
equivalent to the dense matrix `mat`, or `nothing` when no FFT backend is
available. `mat` is `D1^d` without the Nyquist term of a Fourier direction, which
[`spectral_operators`](@ref) adds to both. Defined by the `AbstractFFTs` extension for `FourierCollocation` and
`ChebyshevCollocation`; the default is `nothing`.
"""
fast_spectral_operator(spec, grid, d, mat) = nothing

"""
    apply_along(op, X, ::Val{J})

Apply the whole-direction derivative operator `op` along axis `J` of `X`. For a
matrix `op` this is `op * X` contracted over axis `J`; the `AbstractFFTs`
extension adds FFT operators.
"""
function apply_along(mat::AbstractMatrix, X::AbstractVector, ::Val{1})
    return mat * X
end

function apply_along(mat::AbstractMatrix, X::AbstractArray{T, N}, ::Val{J}) where {T, N, J}
    sz = size(X)
    m = size(mat, 1)
    J == 1 && return reshape(mat * reshape(X, sz[1], :), m, sz[2:end]...)
    J == N && return reshape(reshape(X, :, sz[N]) * transpose(mat), sz[1:(N - 1)]..., m)
    nb = prod(sz[1:(J - 1)])
    na = prod(sz[(J + 1):end])
    Xr = reshape(X, nb, sz[J], na)
    Y = similar(X, promote_type(eltype(mat), T), (sz[1:(J - 1)]..., m, sz[(J + 1):end]...))
    Yr = reshape(Y, nb, m, na)
    for a in 1:na
        LinearAlgebra.mul!(view(Yr, :, :, a), view(Xr, :, :, a), transpose(mat))
    end
    return Y
end

# For even `N` the first-derivative matrix annihilates the Nyquist mode
# `v = [(-1)^i for i in 1:N]`, so the even derivatives of that mode, the rank-one term
# `coefficient * v * v'`, are added to `D1^order` and to its FFT form, wherever they are
# applied to whole arrays. An operator takes the term as a whole or not at all: only with
# `coefficient <= floatmax(T) / 2N`, so that the entries of its matrix, which are at most
# `N * coefficient` without the term, cannot overflow. Applying it to very large values
# still can, and then the result without the term is kept. The pointwise rows of the
# symbolic form do not get the term (`pointwise_matrix`): a sum over symbolic taps cannot
# fall back at run time.

nyquist_sign(i) = isodd(i) ? -1 : 1

# `z - z` is not zero for `Inf` and `NaN`, including in the partials of a dual number
function finite_add(y, c)
    z = y + c
    return iszero(z - z) ? z : y
end

"""
    NyquistMatrix(base, coefficient, rowsigns)

The rows `base` of a Fourier differentiation matrix with the Nyquist term
`coefficient * rowsigns[i] * (-1)^j` added.
"""
struct NyquistMatrix{T, M <: AbstractMatrix{T}} <: AbstractMatrix{T}
    base::M
    coefficient::T
    rowsigns::Vector{Int}
end

Base.size(A::NyquistMatrix) = size(A.base)
Base.getindex(A::NyquistMatrix, i::Int, j::Int) =
    A.base[i, j] + A.rowsigns[i] * nyquist_sign(j) * A.coefficient
# keeps the term apart from the rows, so that applying them can leave it out
Base.getindex(A::NyquistMatrix, rows::AbstractVector{<:Integer}, ::Colon) =
    NyquistMatrix(A.base[rows, :], A.coefficient, A.rowsigns[rows])

"""
    NyquistOperator(op, coefficient, rowsigns)

The whole-direction operator `op` with the Nyquist term added to its result wherever
that is finite.
"""
struct NyquistOperator{F, T}
    op::F
    coefficient::T
    rowsigns::Vector{Int}
end

# Adds the term to `Y`, the result of applying the operator without it to `X` along `J`.
function add_nyquist_term!(Y, X, coefficient, rowsigns, ::Val{J}) where {J}
    sz = size(X)
    n = sz[J]
    nb = prod(sz[1:(J - 1)])
    na = prod(sz[(J + 1):end])
    Xr = reshape(X, nb, n, na)
    Yr = reshape(Y, nb, length(rowsigns), na)
    # summed in the element type of `Y`, so that integer and unsigned inputs do not wrap
    R = eltype(Y)
    for a in 1:na, b in 1:nb
        mode = zero(R)
        for j in 1:n
            mode += nyquist_sign(j) * R(Xr[b, j, a])
        end
        term = coefficient * mode
        if !iszero(mode - mode)
            # the sum overflowed, which the derivative may not: sum a power of two smaller
            scale = nextpow(2, n)
            mode = zero(R)
            for j in 1:n
                mode += nyquist_sign(j) * (R(Xr[b, j, a]) / scale)
            end
            term = (scale * coefficient) * mode
        end
        for i in eachindex(rowsigns)
            Yr[b, i, a] = finite_add(Yr[b, i, a], rowsigns[i] * term)
        end
    end
    return Y
end

function apply_along(A::NyquistMatrix, X::AbstractVector, ::Val{1})
    return add_nyquist_term!(A.base * X, X, A.coefficient, A.rowsigns, Val(1))
end

function apply_along(A::NyquistMatrix, X::AbstractArray{T, N}, ::Val{J}) where {T, N, J}
    Y = apply_along(A.base, X, Val(J))
    return add_nyquist_term!(Y, X, A.coefficient, A.rowsigns, Val(J))
end

function apply_along(A::NyquistOperator, X::AbstractArray, ::Val{J}) where {J}
    Y = apply_along(A.op, X, Val(J))
    return add_nyquist_term!(Y, X, A.coefficient, A.rowsigns, Val(J))
end

"""
    add_nyquist_mode(spec, grid, order, mat, fast)

`mat` and `fast` (or `nothing`), the order-`order` operators built from the
first-derivative matrix, completed with the Nyquist mode where `spec` needs it.
"""
add_nyquist_mode(spec, grid, order, mat, fast) = mat, fast

function add_nyquist_mode(spec::FourierCollocation, grid, order, mat, fast)
    N = spec.n
    (iseven(N) && iseven(order) && order > 0) || return mat, fast
    T = eltype(mat)
    L = grid[end] - grid[1]
    k = N * (π / L)
    # k^order / N = k^(order - 1) * (π / L), multiplied in halves so that no
    # intermediate overflows before the result does
    h = order ÷ 2
    coefficient = T((-1)^h * ((k^(h - 1) * (π / L)) * k^h))
    # false for `Inf` and `NaN` too
    abs(coefficient) <= floatmax(T) / (2N) || return mat, fast
    rowsigns = nyquist_sign.(1:N)
    fast === nothing || (fast = NyquistOperator(fast, coefficient, rowsigns))
    return NyquistMatrix(mat, coefficient, rowsigns), fast
end

# `spectral_diff_matrix` without the Nyquist mode, which `add_nyquist_mode` adds
spectral_base_matrix(spec, grid, order) = spectral_diff_matrix(spec, grid, order)

"""
    spectral_operators(spec, grid, order)

The dense matrix and the FFT operator (or `nothing`) of the order-`order` derivative that
a discretization of `spec` on `grid` applies to whole arrays.
"""
function spectral_operators(spec, grid, order)
    D = spectral_base_matrix(spec, grid, order)
    fast = spec isa AbstractSpectralScheme && spec.fft ?
        fast_spectral_operator(spec, grid, order, D) : nothing
    return add_nyquist_mode(spec, grid, order, D, fast)
end

# the rows of the pointwise (symbolic) form, which leave the Nyquist term out
pointwise_matrix(mat) = mat
pointwise_matrix(mat::NyquistMatrix) = mat.base

"""
The `DifferentialDiscretizer` analogue for `PseudospectralDiscretization`: maps
`Differential(x)^d` to the corresponding `SpectralDerivativeOperator`.
"""
struct SpectralDifferentialDiscretizer{D1} <: AbstractDifferentialDiscretizer
    map::D1
    orders::Any
    icformulas::Any
end

"""
    spectral_grid(spec, a, b)

The collocation grid for `spec` on the domain `[a, b]`.
"""
function spectral_grid(spec::ChebyshevCollocation, a, b)
    n = spec.n
    return [a + (b - a) / 2 * (1 - cospi((k - 1) / (n - 1))) for k in 1:n]
end

function spectral_grid(spec::FourierCollocation, a, b)
    return collect(range(a, b, spec.n + 1))
end

function spectral_grid(spec::AbstractVector, a, b)
    issorted(spec) || throw(ArgumentError("Custom collocation grids must be sorted in ascending order."))
    (spec[1] ≈ a && spec[end] ≈ b) ||
        throw(ArgumentError("Custom collocation grid endpoints $(spec[1]), $(spec[end]) do not match the domain [$a, $b]."))
    return collect(spec)
end

"""
    spectral_diff_matrix(spec, grid, order)

Differentiation matrix of order `order` for the collocation scheme `spec` on
`grid`. Fourier directions use the explicit trigonometric-interpolant first
derivative matrix (Trefethen, *Spectral Methods in MATLAB*) raised to `order`.
For even `N` that matrix annihilates the Nyquist mode, so its term is added back for
even `order`; it stays zero for odd `order`.
Chebyshev–Lobatto directions use the Weideman–Reddy `chebdif` recursion, which
builds every order directly with the negative-sum trick and stays finite for
thousands of nodes. Custom grids use the maximal-stencil Fornberg weights, i.e.
the polynomial-interpolant differentiation matrix, which overflow beyond roughly a
thousand nodes.
"""
function spectral_diff_matrix(spec, grid, order)
    n = length(grid)
    order < n ||
        throw(ArgumentError("Cannot take derivative order $order on $n collocation points."))
    D = zeros(eltype(grid), n, n)
    for i in 1:n
        D[i, :] = calculate_weights(order, grid[i], grid)
    end
    return D
end

function spectral_diff_matrix(spec::ChebyshevCollocation, grid, order)
    n = spec.n
    order < n ||
        throw(ArgumentError("Cannot take derivative order $order on $n collocation points."))
    T = float(eltype(grid))
    # Weideman & Reddy, "A MATLAB differentiation matrix suite" (2000), `chebdif`, on the
    # descending nodes cos(πk/(n-1)); the grid here is the affine image with the same index
    # order, x = a + (b - a)/2 (1 - cos(πk/(n-1))), so the result scales by (-2/(b - a))^order.
    N = n - 1
    k = 0:N
    th = k .* (T(π) / N)
    n1 = N ÷ 2
    n2 = (N + 1) ÷ 2   # ceil(n/2) rows, flipped, complete the differences without cancellation
    Tm = repeat(th ./ 2, 1, n)
    DX = 2 .* sin.(permutedims(Tm) .+ Tm) .* sin.(permutedims(Tm) .- Tm)
    DX = vcat(DX[1:(n1 + 1), :], -reverse(reverse(DX[1:n2, :]; dims = 1); dims = 2))
    DX[diagind(DX)] .= one(T)
    C = T[(-1)^(i + j) for i in k, j in k]
    C[1, :] .*= 2
    C[end, :] .*= 2
    C[:, 1] ./= 2
    C[:, end] ./= 2
    Z = 1 ./ DX
    Z[diagind(Z)] .= zero(T)
    D = Matrix{T}(I, n, n)
    for ell in 1:order
        D = ell .* Z .* (C .* repeat(diag(D), 1, n) .- D)
        D[diagind(D)] .= .-vec(sum(D; dims = 2))
    end
    return D .* (-2 / T(grid[end] - grid[1]))^order
end

function spectral_diff_matrix(spec::FourierCollocation, grid, order)
    D = spectral_base_matrix(spec, grid, order)
    return Matrix(first(add_nyquist_mode(spec, grid, order, D, nothing)))
end

function spectral_base_matrix(spec::FourierCollocation, grid, order)
    N = spec.n
    L = grid[end] - grid[1]
    D = zeros(eltype(grid), N, N)
    for i in 1:N, j in 1:N
        i == j && continue
        k = i - j
        if iseven(N)
            D[i, j] = (π / L) * (-1)^k * cot(π * k / N)
        else
            D[i, j] = (π / L) * (-1)^k * csc(π * k / N)
        end
    end
    return D^order
end

"""
    spectral_taps_rowmap(spec, n)

The tapped grid indices and the grid-index-to-matrix-row map for `spec` on a
grid of `n` points.
"""
spectral_taps_rowmap(spec, n) = collect(1:n), collect(1:n)
function spectral_taps_rowmap(spec::FourierCollocation, n)
    # Interior indices are 2:n; matrix index j pairs with grid index j + 1.
    # Grid index 1 aliases grid index n, i.e. matrix index n - 1 = spec.n.
    return collect(2:n), [mod(i - 2, spec.n) + 1 for i in 1:n]
end

function PDEBase.construct_differential_discretizer(
        pdesys, s::DiscreteSpace, discretization::PseudospectralDiscretization, orders
    )
    differentialmap = Dict{Differential, SpectralDerivativeOperator}()
    for x in s.x̄
        spec = discretization.dxs[x]
        grid = s.grid[x]
        n = length(grid)
        taps, rowmap = spectral_taps_rowmap(spec, n)
        for d in union(orders[x], [1])
            D, fast = spectral_operators(spec, grid, d)
            differentialmap[Differential(x)^d] = SpectralDerivativeOperator(
                d, D, taps, rowmap, fast
            )
        end
    end
    return SpectralDifferentialDiscretizer{typeof(differentialmap)}(
        differentialmap, orders, array_ic_formulas(pdesys, s)
    )
end

"""
`central_difference_weights_and_stencil` for `SpectralDerivativeOperator`:
the stencil of an interior point is the full matrix row over all collocation
points of the direction.
"""
function central_difference_weights_and_stencil(
        D::SpectralDerivativeOperator, II, s, bs, jx, u
    )
    j, x = jx
    ndims(u, s) == 0 && return 0
    I1 = unitindex(ndims(u, s), j)
    weights = pointwise_matrix(D.mat)[D.rowmap[II[j]], :]
    Itap = [II + (k - II[j]) * I1 for k in D.taps]
    return weights, Itap
end

"""
    spectral_eval(ex, II, s, derivweights, indexmap)

Evaluate the expression `ex` at grid point `II` under spectral discretization.
Spatial differentials become differentiation-matrix row dots; dependent
variable calls become the matching discrete unknown (boundary literals resolve
to the boundary index via `newindex`); independent variables become their grid
value. This is the collocation analogue of the substitution rules used by the
finite difference path, and transparently handles nested derivative terms such
as `Dx(a(u) * Dx(u))` by evaluating the argument at every tap of the outer
derivative row.
"""
function spectral_eval(ex, II, s, derivweights, indexmap)
    ex = safe_unwrap(ex)
    if !iscall(ex)
        for (x, j) in indexmap
            isequal(ex, safe_unwrap(x)) && return s.grid[x][II[j]]
        end
        return ex
    end
    op = operation(ex)
    args = arguments(ex)
    if op isa Differential
        x = op.x
        if s.time !== nothing && isequal(safe_unwrap(x), safe_unwrap(s.time))
            return op(spectral_eval(args[1], II, s, derivweights, indexmap))
        end
        haskey(indexmap, x) || throw(
            ArgumentError("Cannot take a spectral derivative with respect to $x, which is not an independent variable of the discretized equation.")
        )
        D = derivweights.map[Differential(x)^op.order]
        return spectral_apply(D, args[1], II, s, derivweights, indexmap, x)
    elseif op isa Integral
        throw(ArgumentError("PseudospectralDiscretization does not yet support `Integral` terms, got $ex. Please post an issue if you need this feature."))
    elseif any(o -> isequal(op, o), s.vars.depvar_ops)
        u = depvar(ex, s)
        return s.discvars[u][newindex(ex, II, s, indexmap)]
    else
        return op(Tuple(spectral_eval(a, II, s, derivweights, indexmap) for a in args)...)
    end
end

"""
    spectral_apply(D, inner, II, s, derivweights, indexmap, x)

`Differential(x)^d(inner)` at `II` as a differentiation-matrix row dot. When
`inner` is a dependent variable call the literal arguments pin the row (so
`Dx(u(t, a))` is the derivative at the boundary), otherwise `inner` is
recursively evaluated at every tap of the row.
"""
function spectral_apply(D, inner, II, s, derivweights, indexmap, x)
    if iscall(inner) && any(o -> isequal(operation(inner), o), s.vars.depvar_ops)
        u = depvar(inner, s)
        p = x2i(s, u, x)
        # `inner` does not depend on `x`: its derivative vanishes
        p === nothing && return 0
        base = Tuple(newindex(inner, II, s, indexmap))
        row = pointwise_matrix(D.mat)[D.rowmap[base[p]], :]
        vals = map(D.taps) do k
            idx = CartesianIndex(base[1:(p - 1)]..., k, base[(p + 1):end]...)
            s.discvars[u][idx]
        end
        return sym_dot(row, vals)
    else
        j = indexmap[x]
        I1 = unitindex(length(II), j)
        row = pointwise_matrix(D.mat)[D.rowmap[II[j]], :]
        vals = map(D.taps) do k
            spectral_eval(inner, II + (k - II[j]) * I1, s, derivweights, indexmap)
        end
        return sym_dot(row, vals)
    end
end

"""
`generate_finite_difference_rules` for `SpectralDifferentialDiscretizer`.

Emits a substitution rule for every `Differential(x)^d)(u)` appearing, plus a
rule for each term headed by a spatial derivative whose argument is not a
plain dependent variable call (nested derivatives such as `Dx(u * Dx(u))`,
mixed derivatives `Dx(Dy(u))`, and boundary-value derivatives like
`Dx(u(t, 0))`).
"""
function generate_finite_difference_rules(
        II::CartesianIndex, s::DiscreteSpace, depvars, pde::Equation,
        derivweights::SpectralDifferentialDiscretizer, bmap, indexmap;
        contains_integral = false, contains_running_integral = false
    )
    length(II) == 0 && return []
    terms = split_terms(pde, s.x̄)
    rules = Pair[]
    stencilvars = idx_depvars(depvars, s, indexmap)
    for u in stencilvars
        for x in ivs(u, s)
            for d in derivweights.orders[x]
                term = (Differential(x)^d)(u)
                push!(
                    rules,
                    term => spectral_eval(term, II, s, derivweights, indexmap)
                )
            end
        end
    end
    # Rules for spatial-derivative-headed subterms not covered by the depvar
    # rules above: nested derivatives (`Dx(u * Dx(u))`, `Dx(u^2)`), mixed
    # derivatives, and derivatives of literal boundary values. Diff-headed
    # subterms are evaluated by `spectral_eval`, which handles any deeper
    # nesting itself, so there is no need to descend below them.
    diff_terms = Any[]
    for t in terms
        find_diff_terms!(diff_terms, t, s.x̄)
    end
    for t in unique!(diff_terms)
        push!(rules, t => spectral_eval(t, II, s, derivweights, indexmap))
    end
    return rules
end

function find_diff_terms!(out, t, x̄)
    iscall(t) || return
    op = operation(t)
    if op isa Differential && any(x -> isequal(op.x, x), x̄)
        push!(out, t)
        return
    elseif op isa Integral
        throw(ArgumentError("PseudospectralDiscretization does not yet support `Integral` terms, got $t. Please post an issue if you need this feature."))
    end
    for a in arguments(t)
        find_diff_terms!(out, a, x̄)
    end
    return
end
