# Row order of the implicit-DAE residual. MethodOfLines emits one equation per slice of the
# grid, and ModelingToolkit gives each equation consecutive residual rows, so on a grid of
# more than one dimension no order of the slice equations puts the row of every grid point
# at that point's position in the state vector. The Jacobian is then nonsingular with a
# mostly zero diagonal, which solvers that pivot on or near the diagonal cannot factorize.

"""
    SliceEquations

System metadata key holding the slice equations [`align_equations`](@ref) reordered.
"""
struct SliceEquations end

"""
    align_equations(sys, t)

`sys` with its equations ordered like its unknowns: residual row `i` comes from the
equation that determines unknown `i`, the PDE at its centre point or the boundary
equation at its boundary point. The equations of an unknown whose slices are not all
contiguous in the state vector are merged into one equation (`residual_block`). `sys` is
returned unchanged when the equations cannot be matched to slices of the unknowns.
"""
function align_equations(sys, t)
    unks = map(safe_unwrap, get_unknowns(sys))
    eqs = get_eqs(sys)
    owned = owned_slices(eqs, unks, safe_unwrap(t))
    if owned === nothing
        @debug "Keeping the order of the equations: no slice of the unknowns per equation."
        return sys
    end
    aligned = Equation[]
    for (k, unknown) in enumerate(unks)
        mine = filter(i -> first(owned[i]) == k, eachindex(eqs))
        lin = LinearIndices(size(unknown))
        firstrow(i) = lin[first(last(owned[i]))]
        sort!(mine; by = firstrow)
        contiguous = all(mine) do i
            region = last(owned[i])
            lin[last(region)] - firstrow(i) + 1 == length(region)
        end
        if contiguous
            append!(aligned, eqs[mine])
        else
            push!(aligned, residual_block(eqs[mine], map(i -> last(owned[i]), mine), size(unknown)))
        end
    end
    sys = setmetadata(sys, SliceEquations, eqs)
    return Setfield.@set sys.eqs = aligned
end

# An unknown, by its position, and a region of its grid.
const SliceCandidate = Tuple{Int, CartesianIndices}

# For each equation the `(k, region)` it determines, the slice `region` of `unks[k]`, such
# that every element of every unknown is determined once; `nothing` if there is none.
function owned_slices(eqs, unks, t)
    index = Dict(u => k for (k, u) in enumerate(unks))
    candidates = map(eq -> candidate_slices(eq, unks, index, t), eqs)
    covered = map(u -> falses(size(u)), unks)
    owned = Vector{Union{Nothing, SliceCandidate}}(nothing, length(eqs))
    # The differentiated slices first: an equation that then has no slice left is a
    # constraint which does not read the unknown it determines, such as `Dx(u) + Dy(v) ~ 0`
    # for a pressure, and gets the elements the others leave.
    for (i, cs) in enumerate(candidates)
        isdifferential(eqs[i], t) && length(cs) == 1 || continue
        slice_isfree(covered, only(cs)) || return nothing
        take_slice!(owned, covered, i, only(cs))
    end
    constraints = filter(eachindex(eqs)) do i
        owned[i] === nothing && !any(c -> slice_isfree(covered, c), candidates[i])
    end
    others = filter(i -> owned[i] === nothing, setdiff(eachindex(eqs), constraints))
    assign_slices!(owned, covered, candidates, others, Ref(1000)) || return nothing
    for i in constraints
        k = findfirst(m -> !all(m) && free_box_size(m) == equation_dims(eqs[i]), covered)
        k === nothing && return nothing
        take_slice!(owned, covered, i, (k, free_box(covered[k])))
    end
    all(all, covered) || return nothing
    return owned
end

# The slices of the unknowns `eq` may determine, the likeliest first: those it
# differentiates in time if there are any, else those of the shape of `eq` it reads.
function candidate_slices(eq, unks, index, t)
    dims = equation_dims(eq)
    found, differentiated = SliceCandidate[], SliceCandidate[]
    seen = Set{Any}()
    function candidate(ex)
        unknown, idxs = _parent_and_indices(ex)
        k = get(index, unknown, nothing)
        k === nothing && return nothing
        idxs === nothing && return (k, CartesianIndices(size(unknown)))
        all(i -> i isa Union{Integer, AbstractUnitRange{<:Integer}}, idxs) || return nothing
        return (k, _region(idxs))
    end
    function walk(ex, into)
        ex = safe_unwrap(ex)
        ex isa SymbolicUtils.BasicSymbolic && !(ex in seen) || return
        c = candidate(ex)
        if c !== nothing
            nontrivial_dims(last(c)) == dims && !(c in into) && push!(into, c)
            return
        end
        iscall(ex) || return
        push!(seen, ex)
        inner = _is_time_derivative(ex, t) ? differentiated : into
        foreach(arg -> walk(arg, inner), arguments(ex))
        return
    end
    walk(eq.lhs, found)
    walk(eq.rhs, found)
    isempty(differentiated) || return differentiated
    # A boundary equation, `u[1:1, 2:n-1] ~ ...`, determines its left hand side.
    explicit = candidate(safe_unwrap(eq.lhs))
    explicit in found && return pushfirst!(filter(!=(explicit), found), explicit)
    return sort(found; by = c -> (!on_edge(c, unks), centre_distance(c, found)))
end

# Whether the slice is one layer of points at an edge of the grid, which is what a boundary
# equation determines.
function on_edge((k, region), unks)
    return any(zip(region.indices, size(unks[k]))) do (r, n)
        length(r) == 1 < n && first(r) in (1, n)
    end
end

# How far the slice is from the centre of the slices of its unknown in `found`: a stencil
# of an elliptic equation is centred on the slice it determines.
function centre_distance((k, region), found)
    corners = [first(r) for (j, r) in found if j == k]
    return sum(abs, Tuple(2 * first(region) - reduce(min, corners) - reduce(max, corners)); init = 0)
end

nontrivial_dims(x) = filter(!=(1), collect(Int, size(x)))
equation_dims(eq) = nontrivial_dims(is_array_valued(eq.lhs) ? eq.lhs : eq.rhs)

isdifferential(eq, t) = _time_deriv_order(eq.lhs, t) > 0 || _time_deriv_order(eq.rhs, t) > 0

slice_isfree(covered, (k, region)) = !any(view(covered[k], region))

# The box the elements not covered in `mask` fill, and its size; `nothing` if they do not
# fill one.
function free_box(mask)
    free = [I for I in CartesianIndices(mask) if !mask[I]]
    box = first(free):last(free)
    return length(box) == length(free) ? box : nothing
end
free_box_size(mask) = (box = free_box(mask); box === nothing ? nothing : nontrivial_dims(box))

# Give each of the equations `pending` one of its `candidates` that overlaps no other, by
# propagating forced choices and branching at most `branches[]` times. On failure `owned`
# and `covered` are left in an unspecified state.
function assign_slices!(owned, covered, candidates, pending, branches)
    isfree(c) = slice_isfree(covered, c)
    progress = true
    while progress
        progress = false
        for i in pending
            free = filter(isfree, candidates[i])
            isempty(free) && return false
            length(free) == 1 || continue
            take_slice!(owned, covered, i, only(free))
            progress = true
        end
        pending = filter(i -> owned[i] === nothing, pending)
    end
    isempty(pending) && return true
    i = argmin(i -> count(isfree, candidates[i]), pending)
    for c in filter(isfree, candidates[i])
        (branches[] -= 1) < 0 && return false
        trial_owned, trial_covered = copy(owned), map(copy, covered)
        take_slice!(trial_owned, trial_covered, i, c)
        rest = filter(!=(i), pending)
        if assign_slices!(trial_owned, trial_covered, candidates, rest, branches)
            copyto!(owned, trial_owned)
            foreach(copyto!, covered, trial_covered)
            return true
        end
    end
    return false
end

function take_slice!(owned, covered, i, c)
    owned[i] = c
    covered[first(c)][last(c)] .= true
    return
end

"""
    residual_block(eqs, regions, dims)

One equation for a whole array unknown of size `dims`, `zeros(prod(dims)) ~ residuals`,
where the residuals of `eqs[i]` are at the elements `regions[i]` of the unknown.
"""
function residual_block(eqs, regions, dims)
    values = map(eqs) do eq
        lhs, rhs = safe_unwrap(eq.lhs), safe_unwrap(eq.rhs)
        is_literal_zero(unwrap_const(lhs)) ? rhs : rhs - lhs
    end
    place = PlaceBlocks(Tuple(dims), Tuple(regions))
    return zeros(prod(dims)) ~ SymbolicUtils.term(
        place, values...; type = Vector{Real}, shape = place_shape(place)
    )
end

is_literal_zero(x) = x isa Union{Number, AbstractArray{<:Number}} && all(iszero, x)

"""
    PlaceBlocks(dims, regions)(values...)

The vector `vec(A)` of an array `A` of size `dims` with `values[i]` at `regions[i]`. A value
is an array with as many elements as its region, or a scalar for a region of one element.
The regions are a tuple so that equal operators are egal, which hash consing relies on.
"""
struct PlaceBlocks{N, R <: Tuple}
    dims::NTuple{N, Int}
    regions::R
end

function (place::PlaceBlocks)(values...)
    T = promote_type(map(eltype, values)...)
    return BlockVector{T, typeof(place), typeof(values)}(place, values)
end

place_shape(place::PlaceBlocks) = SymbolicUtils.ShapeVecT((1:prod(place.dims),))

SymbolicUtils.promote_symtype(::PlaceBlocks, _...) = Vector{Real}
SymbolicUtils.promote_shape(place::PlaceBlocks, ::SymbolicUtils.ShapeT...) = place_shape(place)
SymbolicUtils.scalarization_function(::PlaceBlocks) = scalarize_blocks

function scalarize_blocks(place, x, toplevel)
    values = map(value -> SymbolicUtils.scalarize(value, toplevel), SymbolicUtils.arguments(x))
    blocks = BlockVector{Any, typeof(place), typeof(values)}(place, values)
    return [blocks[i] for i in eachindex(blocks)]
end

"""
The result of `PlaceBlocks`. It is lazy so that `copyto!`, which is how generated code
stores it, writes each block straight to the destination.
"""
struct BlockVector{T, P <: PlaceBlocks, V} <: AbstractVector{T}
    place::P
    values::V
end

Base.size(blocks::BlockVector) = (prod(blocks.place.dims),)

function Base.getindex(blocks::BlockVector{T}, i::Int) where {T}
    @boundscheck checkbounds(blocks, i)
    I = CartesianIndices(blocks.place.dims)[i]
    k = findfirst(region -> I in region, blocks.place.regions)
    region, value = blocks.place.regions[k], blocks.values[k]
    value isa AbstractArray || return convert(T, value)
    return convert(T, value[LinearIndices(region)[I - first(region) + oneunit(I)]])
end

function Base.copyto!(dest::AbstractVector, blocks::BlockVector)
    length(dest) == length(blocks) ||
        throw(DimensionMismatch("cannot store $(length(blocks)) residuals in $(length(dest)) rows"))
    A = reshape(dest, blocks.place.dims)
    # `ntuple` rather than a loop, whose index into the tuples would allocate.
    ntuple(Val(length(blocks.values))) do i
        place_block!(A, blocks.place.regions[i], blocks.values[i])
    end
    return dest
end

# Not inlined: one compiled method then serves every region of every system.
@noinline function place_block!(A, region, value)
    block = view(A, region.indices...)
    if !(value isa AbstractArray)
        fill!(block, value)
    elseif size(value) == size(block)
        # Unary `+` because broadcasting `identity` is a slower, scalar `copyto!`.
        broadcast!(+, block, value)
    else
        copyto!(block, value)
    end
    return nothing
end
