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
    finish!(owned, covered) = place_constraints!(owned, covered, eqs, constraints)
    assign_slices!(finish!, owned, covered, candidates, others, Ref(1000)) || return nothing
    return is_partition(owned, covered) ? owned : nothing
end

# Whether every element of every unknown is in exactly one of the slices, of which `covered`
# is the union.
function is_partition(owned, covered)
    return all(!isempty ∘ last, owned) && all(all, covered) &&
        sum(length ∘ last, owned) == sum(length, covered)
end

# Give each constraint the box of elements an unknown has left; whether that covers all.
function place_constraints!(owned, covered, eqs, constraints)
    for i in constraints
        boxes = map(free_box, covered)
        k = findfirst(box -> box !== nothing && nontrivial_dims(box) == equation_dims(eqs[i]), boxes)
        k === nothing && return false
        take_slice!(owned, covered, i, (k, boxes[k]))
    end
    return all(all, covered)
end

# The slices of the unknowns `eq` may determine, the likeliest first: those it
# differentiates in time if there are any, else those of the shape of `eq` it reads.
function candidate_slices(eq, unks, index, t)
    dims = equation_dims(eq)
    found, differentiated = SliceCandidate[], SliceCandidate[]
    seen = Set{Any}()
    weights = Dict{Any, Float64}()
    function candidate(ex)
        unknown, idxs = _parent_and_indices(ex)
        k = get(index, unknown, nothing)
        k === nothing && return nothing
        idxs === nothing && return (k, CartesianIndices(size(unknown)))
        all(i -> i isa Union{Integer, AbstractUnitRange{<:Integer}}, idxs) || return nothing
        return (k, _region(idxs))
    end
    function found!(into, c, weight)
        nontrivial_dims(last(c)) == dims || return
        c in into || push!(into, c)
        key = (first(c), last(c).indices)
        weights[key] = max(weight, get(weights, key, 0.0))
        return
    end
    # `row` is the innermost operator of one row around `ex`, which reads a whole direction.
    function walk(ex, into, weight = 1.0, row = nothing)
        ex = safe_unwrap(ex)
        ex isa SymbolicUtils.BasicSymbolic && !(ex in seen) || return
        c = candidate(ex)
        if c !== nothing
            found!(into, c, weight)
            row === nothing || ndims(last(c)) == length(size(ex)) || return
            foreach(((c, w),) -> found!(into, c, weight * w), end_slices(c, row))
            return
        end
        iscall(ex) || return
        push!(seen, ex)
        inner = _is_time_derivative(ex, t) ? differentiated : into
        weight *= constant_factor(ex)
        is_operator_row(operation(ex)) && (row = operation(ex))
        foreach(arg -> walk(arg, inner, weight, row), arguments(ex))
        return
    end
    walk(eq.lhs, found)
    walk(eq.rhs, found)
    isempty(differentiated) || return differentiated
    # A boundary equation, `u[1:1, 2:n-1] ~ ...`, determines its left hand side.
    explicit = candidate(safe_unwrap(eq.lhs))
    explicit in found && return pushfirst!(filter(!=(explicit), found), explicit)
    # A dense stencil reads both ends of the grid alike, but weights its own end the most.
    weight(c) = weights[(first(c), last(c).indices)]
    return sort(found; by = c -> (!on_edge(c, unks), centre_distance(c, found), -weight(c)))
end

is_operator_row(op) = op isa SpectralApply && op.mat isa AbstractMatrix && size(op.mat, 1) == 1

# The first and the last layer of the slice in the direction `row` acts along, one of which
# a boundary equation determines, with their weights in `row`. None if the unknown has not
# all the dimensions of the operand, whose direction `J` is then not the slice's.
end_slices(c, ::Nothing) = ()
function end_slices((k, region), row::SpectralApply{J, S}) where {J, S}
    ndims(region) == length(S) || return ()
    r = region.indices[J]
    length(r) == size(row.mat, 2) || return ()
    layer(i) = (k, CartesianIndices(ntuple(d -> d == J ? (i:i) : region.indices[d], ndims(region))))
    return ((layer(first(r)), abs(row.mat[1, 1])), (layer(last(r)), abs(row.mat[1, end])))
end

# The magnitude of the constants in the product `ex`, elementwise or not; 1 if it is none.
function constant_factor(ex)
    op, args = operation(ex), arguments(ex)
    if op === broadcast || op === mol_broadcast
        op, args = unwrap_const(first(args)), Iterators.drop(args, 1)
    end
    op === (*) || return 1.0
    return prod(args; init = 1.0) do arg
        value = unwrap_const(arg)
        value isa Union{Number, AbstractArray{<:Number}} ? Float64(maximum(abs, value; init = 0.0)) : 1.0
    end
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

# The box the elements not covered in `mask` fill; `nothing` if they do not fill one.
function free_box(mask)
    lo = findfirst(!, mask)
    lo === nothing && return nothing
    box = CartesianIndex(lo):CartesianIndex(findlast(!, mask))
    return length(box) == count(!, mask) && !any(view(mask, box)) ? box : nothing
end

# Give each of the equations `pending` one of its `candidates` that overlaps no other, by
# propagating forced choices and branching at most `branches[]` times. An assignment counts
# only if `finish!(owned, covered)` accepts it. On failure `owned` and `covered` are left in
# an unspecified state.
function assign_slices!(finish!, owned, covered, candidates, pending, branches)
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
    isempty(pending) && return finish!(owned, covered)
    i = argmin(i -> count(isfree, candidates[i]), pending)
    for c in filter(isfree, candidates[i])
        (branches[] -= 1) < 0 && return false
        trial_owned, trial_covered = copy(owned), map(copy, covered)
        take_slice!(trial_owned, trial_covered, i, c)
        rest = filter(!=(i), pending)
        if assign_slices!(finish!, trial_owned, trial_covered, candidates, rest, branches)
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
    values = map(eqs, regions) do eq, region
        lhs, rhs = safe_unwrap(eq.lhs), safe_unwrap(eq.rhs)
        value = is_literal_zero(unwrap_const(lhs)) ? rhs : rhs - lhs
        is_array_valued(value) || return value
        size(value) == size(region) && return lazy_outermost(value)
        return safe_unwrap(array_reshape(value, size(region)))
    end
    place = PlaceBlocks(Tuple(dims), Tuple(regions))
    return zeros(prod(dims)) ~ place_blocks_term(Any[place, values...])
end

# `ex`, if it is a sum, with the outermost addition left to the write into the output, which
# saves an array of the size of `ex`.
function lazy_outermost(ex)
    iscall(ex) || return ex
    op, args = operation(ex), collect(Any, arguments(ex))
    if op === (+) && all(arg -> is_array_valued(arg) && size(arg) == size(ex), args)
        # The two terms of a residual come in either order, each of which would compile anew.
        length(args) == 2 && sort!(args; by = is_product)
        pushfirst!(args, +)
    elseif op !== mol_broadcast || unwrap_const(first(args)) !== +
        return ex
    end
    return SymbolicUtils.Term{SymbolicUtils.SymReal}(
        lazy_broadcast, args; type = SymbolicUtils.symtype(ex), shape = SymbolicUtils.shape(ex)
    )
end

is_product(ex) = iscall(ex) && operation(ex) === (*)

"""
    lazy_broadcast(+, As...)

`broadcast(+, As...)` for a block of [`place_blocks`](@ref), as a [`LazyBlock`](@ref) if
the element types of `As` determine that of the sum and it is not computed eagerly, as that
of two ranges is.
"""
@inline function lazy_broadcast(::typeof(+), As...)
    has_concrete_numbers(typeof(As)) || return broadcast(+, As...)
    bc = Base.Broadcast.broadcasted(+, As...)
    bc isa Base.Broadcast.Broadcasted || return bc
    T = typeof(+(map(zero ∘ eltype, As)...))
    return LazyBlock{T, length(axes(bc)), typeof(bc)}(bc)
end

Base.@assume_effects :foldable function has_concrete_numbers(::Type{As}) where {As <: Tuple}
    return all(A -> eltype(A) <: Number && isconcretetype(eltype(A)), fieldtypes(As))
end

"""
An array that is evaluated when it is written to another.
"""
struct LazyBlock{T, N, B <: Base.Broadcast.Broadcasted} <: AbstractArray{T, N}
    bc::B
end

Base.Broadcast.broadcastable(block::LazyBlock) = block.bc
Base.size(block::LazyBlock) = map(length, axes(block.bc))
Base.@propagate_inbounds function Base.getindex(block::LazyBlock{<:Any, N}, I::Vararg{Int, N}) where {N}
    return block.bc[I...]
end

# Rebuilt (by `substitute`), scalarized and fused as the `broadcast` it stands for.
function TermInterface.maketerm(
        T::Type{SymbolicUtils.BasicSymbolic{SymbolicUtils.SymReal}}, ::typeof(lazy_broadcast),
        args, metadata; kw...
    )
    return lazy_outermost(TermInterface.maketerm(T, mol_broadcast, args, metadata))
end
function SymbolicUtils.scalarization_function(::typeof(lazy_broadcast))
    return SymbolicUtils.scalarization_function(broadcast)
end
@static if isdefined(SymbolicUtils.Code, :is_elementwise_call)
    SymbolicUtils.Code.is_elementwise_call(::typeof(lazy_broadcast)) = true
end

is_literal_zero(x) = x isa Union{Number, AbstractArray{<:Number}} && all(iszero, x)

"""
    PlaceBlocks(dims, regions)

Where [`place_blocks`](@ref) puts its blocks in an array of size `dims`. The regions are a
tuple so that equal values are egal, which hash consing relies on.
"""
struct PlaceBlocks{N, R <: Tuple}
    dims::NTuple{N, Int}
    regions::R
end

"""
    place_blocks(place::PlaceBlocks, blocks...)

The vector `vec(A)` of an array `A` with `blocks[i]` at `place.regions[i]`. A block is an
array of the size of its region, or a scalar for a region of one element.
"""
function place_blocks(place::PlaceBlocks, blocks...)
    T = block_eltype(typeof(blocks))
    return BlockVector{T, typeof(place), typeof(blocks)}(place, blocks)
end

# The blocks keep their own element types, as separate equations do, rather than promote.
# Folded at compile time: `map` over a tuple of 32 or more blocks allocates.
Base.@assume_effects :foldable function block_eltype(::Type{B}) where {B <: Tuple}
    return mapreduce(eltype, typejoin, fieldtypes(B))
end

function place_blocks_term(args)
    place = unwrap_const(first(args))
    return SymbolicUtils.Term{SymbolicUtils.SymReal}(
        place_blocks, args; type = Vector{Real},
        shape = SymbolicUtils.ShapeVecT((1:prod(place.dims),))
    )
end

# The shape is in the value of the first argument, which `promote_shape` does not see.
function TermInterface.maketerm(
        ::Type{SymbolicUtils.BasicSymbolic{SymbolicUtils.SymReal}}, ::typeof(place_blocks),
        args, metadata; kw...
    )
    return place_blocks_term(collect(Any, args))
end

SymbolicUtils.scalarization_function(::typeof(place_blocks)) = scalarize_place_blocks

function scalarize_place_blocks(_, x, toplevel)
    args = SymbolicUtils.arguments(x)
    place = unwrap_const(first(args))
    elements = Array{Any}(undef, place.dims)
    for (region, block) in zip(place.regions, Iterators.drop(args, 1))
        # Under the reshape, whose own elements are opaque to differentiation.
        iscall(block) && operation(block) isa AxisReshape && (block = only(arguments(block)))
        scalars = SymbolicUtils.scalarize(block, toplevel)
        elements[region] = scalars isa AbstractArray ? reshape(scalars, size(region)) : fill(scalars, size(region))
    end
    return [element for element in vec(elements)]
end

"""
The result of [`place_blocks`](@ref). It is lazy so that `copyto!`, which is how generated
code stores it, writes each block straight to the destination.
"""
struct BlockVector{T, P <: PlaceBlocks, B <: Tuple} <: AbstractVector{T}
    place::P
    blocks::B
end

Base.size(v::BlockVector) = (prod(v.place.dims),)

function Base.getindex(v::BlockVector, i::Int)
    @boundscheck checkbounds(v, i)
    I = CartesianIndices(v.place.dims)[i]
    k = findfirst(region -> I in region, v.place.regions)
    region, block = v.place.regions[k], v.blocks[k]
    return block isa AbstractArray ? block[I - first(region) + oneunit(I)] : block
end

# Dense arrays and views are what generated code writes to. A wider signature would be
# ambiguous with the methods other array types have for any source.
function Base.copyto!(dest::Union{DenseVector, SubArray{<:Any, 1}}, v::BlockVector)
    write_blocks!(view(dest, eachindex(dest)[1:length(v)]), v.place, v.blocks)
    return dest
end

# With `fuse_broadcasts = true` an elementwise call is generated as `broadcasted` of its
# first argument over its lazy arguments, and materialized into the output. Counting
# `place_blocks` as one gives each block its own broadcast straight into its region.
@static if isdefined(SymbolicUtils.Code, :is_elementwise_call)
    SymbolicUtils.Code.is_elementwise_call(::typeof(place_blocks)) = true
end

struct BlockStyle <: Base.Broadcast.BroadcastStyle end

# The blocks are one argument, since they do not broadcast against each other.
@inline function Base.Broadcast.broadcasted(place::PlaceBlocks, blocks...)
    return Base.Broadcast.Broadcasted{BlockStyle}(
        place, ((place => blocks,),), (Base.OneTo(prod(place.dims)),)
    )
end

@inline function Base.copyto!(dest::AbstractVector, bc::Base.Broadcast.Broadcasted{BlockStyle})
    place, blocks = only(only(bc.args))
    write_blocks!(dest, place, blocks)
    return dest
end

function Base.copy(bc::Base.Broadcast.Broadcasted{BlockStyle})
    place, blocks = only(only(bc.args))
    v = place_blocks(place, map(block -> block isa Number ? block : broadcast(+, block), blocks)...)
    k = findfirst(block -> block isa AbstractArray, v.blocks)
    return copyto!(similar(k === nothing ? v : v.blocks[k], eltype(v), length(v)), v)
end

# Only an output takes the blocks as they are: another broadcast reads them as an array.
Base.Broadcast.broadcastable(bc::Base.Broadcast.Broadcasted{BlockStyle}) = copy(bc)

@inline function write_blocks!(dest, place, blocks)
    write_each_block!(reshape(dest, place.dims), place.regions, blocks)
    return
end

# Unrolled, because an index into a tuple of different types that is not a literal boxes it.
@generated function write_each_block!(A, regions, blocks)
    # `@inline` like its callers: a layer less to compile for each set of block types.
    writes = [:(write_block!(A, regions[$i], blocks[$i])) for i in 1:fieldcount(blocks)]
    return Expr(:block, Expr(:meta, :inline), writes..., nothing)
end

# Not inlined, so that all regions with one type of block share a compiled method.
@noinline function write_block!(A, region, block)
    dest = view(A, region.indices...)
    if block isa Number
        fill!(dest, block)
    elseif block isa Base.Broadcast.Broadcasted
        copyto!(dest, block)
    elseif block isa LazyBlock
        copyto!(dest, block.bc)
    else
        # Unary `+` because broadcasting `identity` is a slower, scalar `copyto!`.
        broadcast!(+, dest, block)
    end
    return
end
