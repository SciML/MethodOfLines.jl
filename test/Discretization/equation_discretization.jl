# Tests for equation discretization: the interior of each supported PDE is represented as
# symbolic array equations over slices of the array variables.
# Unsupported patterns fall back to pointwise equations automatically.

using MethodOfLines, ModelingToolkit, OrdinaryDiffEq, DomainSets, Symbolics
using LinearAlgebra: UniformScaling, eigvals
import ForwardDiff
using SciMLBase
using SciMLBase: successful_retcode
using OrdinaryDiffEqRosenbrock: Rodas4
using OrdinaryDiffEqSSPRK: SSPRK22
using OrdinaryDiffEqLowOrderRK: SplitEuler
using NonlinearSolve: NewtonRaphson
using ModelingToolkit: get_eqs
using SymbolicUtils
using SymbolicUtils: symtype
import RuntimeGeneratedFunctions
using Test
include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

# Solve the compiled ODE form used by explicit-solver tests and return its symbolic
# array system for structural checks.
function solve_discretized(pdesys, dxs, t; disc_kwargs = (;), solver = Rodas4(), kwsolve = (;))
    disc = MOLFiniteDifference(dxs, t; disc_kwargs...)
    sys_arr, _ = symbolic_discretize(pdesys, disc)
    prob_arr = ode_discretize(pdesys, disc)
    sol_arr = solve(prob_arr, solver; reltol = 1.0e-10, abstol = 1.0e-10, kwsolve...)
    return sol_arr, sys_arr
end

# The number of equations whose left/right hand side is an unscalarized symbolic array.
# symtype falls back to typeof for non-symbolic values, and literal-array sides (like the
# zeros rhs of a slice-form equation) only count when the other side is symbolic, so this
# counts exactly the array-form equations. One-element slice equations (single points:
# 1D boundaries, wrap and frame points, corners, extrapolation rows) are the slice
# spelling of a scalar equation and are not counted, so the counts measure how far the
# discretization collapsed.
function narrayeqs(sys)
    return count(isarrayeq, get_eqs(sys))
end

function issymarray(x)
    u = Symbolics.unwrap(x)
    return !(u isa AbstractArray) && symtype(u) <: AbstractArray
end

isarrayeq(eq) = (issymarray(eq.lhs) || issymarray(eq.rhs)) && !issinglepointeq(eq)

function issinglepointeq(eq)
    side = issymarray(eq.lhs) ? eq.lhs : issymarray(eq.rhs) ? eq.rhs : nothing
    return side !== nothing && prod(size(Symbolics.unwrap(side))) == 1
end

# Interior equations carry the time derivative; boundary equations do not. Boundary
# conditions on a face are emitted in array form too, so counting only the interior
# expresses "the interior collapsed to a single equation" unambiguously.
isinterioreq(eq) = occursin("Differential(t", string(eq))
narrayeqs_interior(sys) = count(
    eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)
)

function throws_incompatible_layout(pdesys, dxs, t)
    thrown = try
        symbolic_discretize(pdesys, MOLFiniteDifference(dxs, t))
        nothing
    catch e
        e
    end
    return thrown isa ArgumentError &&
        occursin("incompatible layout", sprint(showerror, thrown))
end

function _interior_treesize(sys)
    treesize(x) = let u = Symbolics.unwrap(x)
        SymbolicUtils.iscall(u) ? 1 + sum(treesize, SymbolicUtils.arguments(u); init = 0) : 1
    end
    return sum(
        treesize(eq.lhs) + treesize(eq.rhs)
            for eq in get_eqs(sys) if isinterioreq(eq) && isarrayeq(eq);
        init = 0
    )
end

function treesize(x)
    x = Symbolics.unwrap(x)
    SymbolicUtils.iscall(x) || return 1
    return 1 + sum(treesize, SymbolicUtils.arguments(x); init = 0)
end
interior_treesize(sys) = sum(
    treesize(eq.lhs) + treesize(eq.rhs)
        for eq in get_eqs(sys) if isinterioreq(eq);
    init = 0
)
function leftover_bval(sys, pats)
    return any(get_eqs(sys)) do e
        s = string(e)
        any(p -> occursin(p, s), pats)
    end
end

@testset "1D linear diffusion, Dirichlet BCs" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # The interior must be a single array equation
    @test narrayeqs_interior(sys_arr) == 1

    # Against the analytic solution
    xdisc = sol_arr[x]
    tdisc = sol_arr[t]
    exact = [exp(-pi^2 * ti) * sinpi(xi) for ti in tdisc, xi in xdisc]
    @test maximum(abs.(sol_arr[u(t, x)] .- exact)) < 1.0e-2
end

# Parameterized calls keep `θ` whole.
vecfn_scalar(u, θ) = θ[1] * u
@register_symbolic vecfn_scalar(u, θ::AbstractVector)

vecfn_array(u, θ) = [θ[1] * u]
@register_array_symbolic vecfn_array(u::Real, θ::AbstractVector) begin
    size = (1,)
    eltype = Real
end
struct VectorFunctionWrapper end
(::VectorFunctionWrapper)(u::Number, θ::AbstractVector) = [θ[1] * u]
(::VectorFunctionWrapper)(u::AbstractVector, θ::AbstractVector) = [θ[1] * u[1]]
const vecfn_wrapper = VectorFunctionWrapper()
@parameters (vecfn_parameter::typeof(vecfn_wrapper))(..)[1:1] =
    vecfn_wrapper [tunable = false]

vecfn_rev(θ, u) = θ[1] * u
@register_symbolic vecfn_rev(θ::AbstractVector, u)

function test_parameterized_heat(source; parameters = Any[], map_name = nothing)
    @parameters t x
    @parameters θ[1:2] = [1.0, 0.0]
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + source(u(t, x), θ)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    ps = Any[parameters..., θ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)], ps)

    disc = MOLFiniteDifference([x => 0.05], t)
    sys_arr, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys_arr) == 1
    if map_name !== nothing
        int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
        @test occursin(map_name, string(int_eq))
    end
    function matches_exact(sol)
        exact = [exp((1 - pi^2) * ti) * sinpi(xi) for ti in sol[t], xi in sol[x]]
        return maximum(abs.(sol[u(t, x)] .- exact)) < 1.0e-2
    end
    prob = discretize(pdesys, disc)
    @test prob isa SciMLBase.DAEProblem
    sol_arr = solve(prob)
    @test successful_retcode(sol_arr)
    @test matches_exact(sol_arr)
    # Compiled ODE path: mtkcompile scalarizes the registered calls.
    prob_ode = ode_discretize(pdesys, disc)
    sol_ode = solve(prob_ode, Rodas4(); reltol = 1.0e-10, abstol = 1.0e-10)
    @test successful_retcode(sol_ode)
    @test matches_exact(sol_ode)
    return nothing
end

@testset "1D diffusion, array parameter as scalar coefficient" begin
    test_parameterized_heat((u, θ) -> θ[1] * u)
end

@testset "1D diffusion with parameterized registered function" begin
    test_parameterized_heat(
        (u, θ) -> vecfn_scalar(u, θ); map_name = "array_map_callable("
    )
end

@testset "1D diffusion with vector-valued registered function" begin
    test_parameterized_heat(
        (u, θ) -> vecfn_array(u, θ)[1];
        map_name = "array_map_callable_getindex("
    )
end

@testset "1D diffusion with callable vector parameter" begin
    @test ModelingToolkitBase.isparameter(Symbolics.unwrap(vecfn_parameter))
    test_parameterized_heat(
        (u, θ) -> vecfn_parameter(u, θ)[1];
        parameters = [vecfn_parameter],
        map_name = "array_map_callable_getindex("
    )
end

@testset "Unsupported vector-parameter call falls back" begin
    @parameters t x
    @parameters θ[1:2] = [1.0, 0.0]
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + vecfn_rev(θ, u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)], [θ])

    disc = MOLFiniteDifference([x => 0.05], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 0
end

@testset "Vector-input callable parameter maps over the stacked field" begin
    @parameters t x
    @parameters θ[1:2] = [1.0, 0.0]
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + vecfn_parameter([u(t, x)], θ)[1]
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(
        eq, bcs, domains, [t, x], [u(t, x)], [vecfn_parameter, θ]
    )

    disc = MOLFiniteDifference([x => 0.05], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
    @test occursin("array_map_callable_stacked_getindex(", string(int_eq))
    prob = discretize(pdesys, disc)
    sol = solve(prob)
    @test successful_retcode(sol)
    xdisc = sol[x]
    tdisc = sol[t]
    exact = [exp((1 - pi^2) * ti) * sinpi(xi) for ti in tdisc, xi in xdisc]
    @test maximum(abs.(sol[u(t, x)] .- exact)) < 1.0e-2
end

# Vector-input calls stack the field slices; the callable sees one point's values.
vecfn_prod(x, θ) = θ[1] * x[1] * x[2]
@register_symbolic vecfn_prod(x::AbstractVector, θ::AbstractVector)
vecfn_nested(x, θ) = θ[1] * x[1] * x[2][1]
@register_symbolic vecfn_nested(x::AbstractVector, θ::AbstractVector)
struct VectorPairWrapper end
function (::VectorPairWrapper)(x::AbstractVector, θ::AbstractVector)
    return [θ[1] * x[1] * x[2], -θ[1] * x[1] * x[2]]
end
const vecfn_pair = VectorPairWrapper()
@parameters (vecfn_pair_parameter::typeof(vecfn_pair))(..)[1:2] =
    vecfn_pair [tunable = false]

@testset "Two-field reaction terms through stacked calls" begin
    @parameters t x
    @parameters θ[1:2] = [1.0, 0.0]
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    bcs = [
        u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(0, x) ~ 0.5 * sinpi(x), v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    disc = MOLFiniteDifference([x => 0.05], t)
    function system(ru, rv, ps, name)
        eqs = [Dt(u(t, x)) ~ Dxx(u(t, x)) + ru, Dt(v(t, x)) ~ Dxx(v(t, x)) + rv]
        return PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)], ps; name)
    end
    solve_tight(prob) = solve(prob; abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.05)

    uv = θ[1] * u(t, x) * v(t, x)
    sol_ref = solve_tight(discretize(system(uv, -uv, [θ], :ref), disc))
    scalar_uv = vecfn_prod([u(t, x), v(t, x)], θ)
    pair_uv = vecfn_pair_parameter([u(t, x), v(t, x)], θ)
    cases = (
        (system(scalar_uv, -scalar_uv, [θ], :scalar), "array_map_callable_stacked("),
        (
            system(pair_uv[1], pair_uv[2], [vecfn_pair_parameter, θ], :pair),
            "array_map_callable_stacked_getindex(",
        ),
    )
    for (pdesys, fname) in cases
        sys, _ = symbolic_discretize(pdesys, disc)
        interior = filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys))
        @test length(interior) == 2
        @test all(eq -> occursin(fname, string(eq)), interior)
        sol = solve_tight(discretize(pdesys, disc))
        @test successful_retcode(sol)
        @test maximum(abs.(sol[u(t, x)] .- sol_ref[u(t, x)])) < 1.0e-8
        @test maximum(abs.(sol[v(t, x)] .- sol_ref[v(t, x)])) < 1.0e-8
        sol_ode = solve(
            ode_discretize(pdesys, disc), Rodas4();
            abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.05
        )
        @test successful_retcode(sol_ode)
        @test maximum(abs.(sol_ode[u(t, x)] .- sol_ref[u(t, x)])) < 1.0e-6
    end
end

@testset "Scalars stack with the field slice" begin
    @parameters t x
    @parameters θ[1:2] = [1.0, 0.0]
    @parameters k = 0.5
    @variables u(..) S(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    disc = MOLFiniteDifference([x => 0.05], t)
    solve_tight(prob) = solve(prob; abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.05)
    function system(reaction, ps, name; eqs = Equation[], bcs = bcs, dvs = [u(t, x)])
        eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + reaction
        return PDESystem(vcat(eq, eqs), bcs, domains, [t, x], dvs, ps; name)
    end
    # (stacked input, its symbolic form, parameters)
    cases = (
        (x, x, [θ]), (t, t, [θ]), (k, k, [k, θ]), (1.0, 1.0, [θ]),
    )
    for (input, factor, ps) in cases
        ref = system(θ[1] * u(t, x) * factor, ps, :ref)
        stacked = system(vecfn_prod([u(t, x), input], θ), ps, :stacked)
        sys, _ = symbolic_discretize(stacked, disc)
        @test narrayeqs_interior(sys) == 1
        int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
        @test occursin("array_map_callable_stacked(", string(int_eq))
        sol_ref = solve_tight(discretize(ref, disc))
        sol = solve_tight(discretize(stacked, disc))
        @test successful_retcode(sol)
        @test maximum(abs.(sol[u(t, x)] .- sol_ref[u(t, x)])) < 1.0e-8
    end
    # compiled ODE path
    stacked = system(vecfn_prod([u(t, x), t], θ), [θ], :stacked_ode)
    ref = system(θ[1] * u(t, x) * t, [θ], :ref_ode)
    sol_ode = solve(
        ode_discretize(stacked, disc), Rodas4();
        abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.05
    )
    sol_ref = solve_tight(discretize(ref, disc))
    @test successful_retcode(sol_ode)
    @test maximum(abs.(sol_ode[u(t, x)] .- sol_ref[u(t, x)])) < 1.0e-6
    # a time-only dependent is a scalar too
    ode = [Dt(S(t)) ~ -S(t)]
    bcs_S = vcat(bcs, S(0) ~ 1.0)
    ref = system(
        θ[1] * u(t, x) * S(t), [θ], :ref_S; eqs = ode, bcs = bcs_S, dvs = [u(t, x), S(t)]
    )
    stacked = system(
        vecfn_prod([u(t, x), S(t)], θ), [θ], :stacked_S; eqs = ode, bcs = bcs_S,
        dvs = [u(t, x), S(t)]
    )
    sys, _ = symbolic_discretize(stacked, disc)
    @test narrayeqs_interior(sys) == 1
    sol_ref = solve_tight(discretize(ref, disc))
    sol = solve_tight(discretize(stacked, disc))
    @test successful_retcode(sol)
    @test maximum(abs.(sol[u(t, x)] .- sol_ref[u(t, x)])) < 1.0e-8
end

@testset "Array parameters do not stack" begin
    @parameters t x
    @parameters θ[1:2] = [1.0, 0.0]
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + vecfn_nested([u(t, x), θ], θ)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)], [θ])

    disc = MOLFiniteDifference([x => 0.05], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 0
    sol = solve(discretize(pdesys, disc))
    @test successful_retcode(sol)
    exact = [exp((1 - pi^2) * ti) * sinpi(xi) for ti in sol[t], xi in sol[x]]
    @test maximum(abs.(sol[u(t, x)] .- exact)) < 1.0e-2
end

@testset "Stacked call on a 2D grid" begin
    @parameters t x y
    @parameters θ[1:2] = [1.0, 0.0]
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    lap(w) = Dxx(w) + Dyy(w)
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, x, y) ~ 0.5 * sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0, u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0, y) ~ 0.0, v(t, 1, y) ~ 0.0, v(t, x, 0) ~ 0.0, v(t, x, 1) ~ 0.0,
    ]
    disc = MOLFiniteDifference([x => 0.2, y => 0.2], t)
    function system(ru, rv, ps, name)
        eqs = [
            Dt(u(t, x, y)) ~ lap(u(t, x, y)) + ru, Dt(v(t, x, y)) ~ lap(v(t, x, y)) + rv,
        ]
        return PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, x, y)], ps; name)
    end
    solve_tight(prob) = solve(prob; abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.05)

    uv = θ[1] * u(t, x, y) * v(t, x, y)
    sol_ref = solve_tight(discretize(system(uv, -uv, [θ], :ref2d), disc))
    pair_uv = vecfn_pair_parameter([u(t, x, y), v(t, x, y)], θ)
    pdesys = system(pair_uv[1], pair_uv[2], [vecfn_pair_parameter, θ], :pair2d)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 2
    sol = solve_tight(discretize(pdesys, disc))
    @test successful_retcode(sol)
    @test maximum(abs.(sol[u(t, x, y)] .- sol_ref[u(t, x, y)])) < 1.0e-8
    @test maximum(abs.(sol[v(t, x, y)] .- sol_ref[v(t, x, y)])) < 1.0e-8

    # The coordinate arrays broadcast onto the 2D slice.
    ux = θ[1] * u(t, x, y) * x
    sol_ref = solve_tight(discretize(system(ux, -ux, [θ], :ref2d_x), disc))
    stacked_x = vecfn_prod([u(t, x, y), x], θ)
    pdesys = system(stacked_x, -stacked_x, [θ], :stacked2d_x)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 2
    sol = solve_tight(discretize(pdesys, disc))
    @test successful_retcode(sol)
    @test maximum(abs.(sol[u(t, x, y)] .- sol_ref[u(t, x, y)])) < 1.0e-8

    # They need no field to fill the slice.
    xy = θ[1] * x * y
    sol_ref = solve_tight(discretize(system(xy, -xy, [θ], :ref2d_xy), disc))
    for input in ([x, y], [x, y, t])
        stacked_xy = vecfn_prod(input, θ)
        pdesys = system(stacked_xy, -stacked_xy, [θ], :stacked2d_xy)
        sys, _ = symbolic_discretize(pdesys, disc)
        @test narrayeqs_interior(sys) == 2
        @test !occursin("array_literal", string(get_eqs(sys)))
        sol = solve_tight(discretize(pdesys, disc))
        @test successful_retcode(sol)
        @test maximum(abs.(sol[u(t, x, y)] .- sol_ref[u(t, x, y)])) < 1.0e-8
    end

    # So does a lower-dimensional field.
    @variables w(..)
    bcs_w = vcat(bcs[1:1], bcs[3:6], w(0, x) ~ sinpi(x), w(t, 0) ~ 0.0, w(t, 1) ~ 0.0)
    function system_w(reaction, name)
        eqs = [Dt(u(t, x, y)) ~ lap(u(t, x, y)) + reaction, Dt(w(t, x)) ~ Dxx(w(t, x))]
        return PDESystem(eqs, bcs_w, domains, [t, x, y], [u(t, x, y), w(t, x)], [θ]; name)
    end
    sol_ref = solve_tight(discretize(system_w(θ[1] * u(t, x, y) * w(t, x), :ref2d_w), disc))
    pdesys = system_w(vecfn_prod([u(t, x, y), w(t, x)], θ), :stacked2d_w)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 2
    sol = solve_tight(discretize(pdesys, disc))
    @test successful_retcode(sol)
    @test maximum(abs.(sol[u(t, x, y)] .- sol_ref[u(t, x, y)])) < 1.0e-8
end

@testset "Entries of a matrix parameter" begin
    @parameters t x y
    @parameters D[1:2, 1:2] = [1.0 0.2; 0.2 0.5]
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)

    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0, u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    disc = MOLFiniteDifference([x => 0.1, y => 0.1], t)
    function solution(a, b, c, ps)
        w = u(t, x, y)
        eq = Dt(w) ~ a * Dx(Dx(w)) + 2b * Dx(Dy(w)) + c * Dy(Dy(w))
        @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [w], ps)
        sol = solve(discretize(pdesys, disc); abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.05)
        return sol[w], narrayeqs_interior(first(symbolic_discretize(pdesys, disc)))
    end
    tensor, n = solution(D[1, 1], D[1, 2], D[2, 2], [D])
    ref, nref = solution(1.0, 0.2, 0.5, [])
    @test n == nref
    @test maximum(abs.(tensor .- ref)) < 1.0e-8
end

@testset "1D diffusion, Neumann and Robin BCs" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [
        u(0, x) ~ cospi(x),
        Dx(u(t, 0)) ~ 0.0,
        u(t, 1) + Dx(u(t, 1)) ~ -exp(-pi^2 * t),
    ]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D advection-diffusion, constant coefficient (winding rules)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ -2.0 * Dx(u(t, x)) + 0.1 * Dxx(u(t, x))
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.02], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D nonlinear advection (Burgers-type, coefficient depends on u)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x)) + 0.05 * Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(2x) + 1.0, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.02], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D diffusion with space and time dependent coefficient" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ (1.1 + sinpi(x)) * Dxx(u(t, x)) + (1 + t) * u(t, x)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D diffusion, fourth order approximation (frame points)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.05], t; disc_kwargs = (; approx_order = 4)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # One array equation for the core, plus scalar frame equations near the boundaries
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D diffusion on a nonuniform grid" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    # A deterministic, smoothly stretched nonuniform grid
    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    sol_arr, sys_arr = solve_discretized(pdesys, [x => gridvec], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "2D linear diffusion" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Coupled system of two variables" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eqs = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t, x),
        Dt(v(t, x)) ~ Dxx(v(t, x)) - u(t, x),
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0, x) ~ 0.0,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
end

@testset "1D periodic BCs" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # The stencil is translation invariant across the whole periodic direction, so the
    # interior is one array equation plus the points whose stencils wrap over the seam,
    # which in 1D are single points and stay scalar.
    @test narrayeqs_interior(sys_arr) == 1

    # The periodic solution is a decaying sine wave
    xdisc = sol_arr[x]
    tdisc = sol_arr[t]
    exact = [exp(-4 * pi^2 * ti) * sinpi(2xi) for ti in tdisc, xi in xdisc]
    @test maximum(abs.(sol_arr[u(t, x)] .- exact)) < 1.0e-2
end

@testset "1D periodic advection" begin
    # The winding (upwind) stencils wrap over the seam as well, and asymmetrically: only
    # one end of the interior needs the extra equations for each wind direction.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ -1.5 * Dx(u(t, x)) + 0.02 * Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.02], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "2D periodic BCs in both directions" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(2x) * sinpi(2y),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ u(t, x, 1),
    ]
    domains = [
        t ∈ Interval(0.0, 0.02), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # One equation for the points whose stencils do not wrap, one for each of the four
    # slabs along the seams, and a scalar one for each of the four points where two seams
    # meet: the slabs are the array equations that make this scale.
    @test narrayeqs_interior(sys_arr) == 5

    # and the equation count does not grow with the grid
    counts = map([8, 16]) do n
        disc = MOLFiniteDifference(
            [x => 1 / (n - 1), y => 1 / (n - 1)], t
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test counts[1] == counts[2]
end

@testset "2D periodic in one direction, Dirichlet in the other" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(2x) * sinpi(y),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.02), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # the core plus one slab per seam in x; y contributes no wrapping
    @test narrayeqs_interior(sys_arr) == 3
end

@testset "Brusselator: coupled 2D system, periodic in both directions" begin
    @parameters x y t
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    ∇²(w) = Dxx(w) + Dyy(w)

    brusselator_f(x, y, t) = (((x - 0.3)^2 + (y - 0.6)^2) <= 0.1^2) * (t >= 1.1) * 5.0
    α = 10.0
    u0(x, y, t) = 22(y * (1 - y))^(3 / 2)
    v0(x, y, t) = 27(x * (1 - x))^(3 / 2)

    eqs = [
        Dt(u(x, y, t)) ~ 1.0 + v(x, y, t) * u(x, y, t)^2 - 4.4 * u(x, y, t) +
            α * ∇²(u(x, y, t)) + brusselator_f(x, y, t),
        Dt(v(x, y, t)) ~ 3.4 * u(x, y, t) - v(x, y, t) * u(x, y, t)^2 +
            α * ∇²(v(x, y, t)),
    ]
    domains = [
        x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0), t ∈ Interval(0.0, 2.0),
    ]
    bcs = [
        u(x, y, 0) ~ u0(x, y, 0),
        u(0, y, t) ~ u(1, y, t),
        u(x, 0, t) ~ u(x, 1, t),
        v(x, y, 0) ~ v0(x, y, 0),
        v(0, y, t) ~ v(1, y, t),
        v(x, 0, t) ~ v(x, 1, t),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [x, y, t], [u(x, y, t), v(x, y, t)])

    # five interior equations per variable, as in the single variable 2D case
    counts = map([8, 16]) do n
        disc = MOLFiniteDifference(
            [x => 1 / n, y => 1 / n], t
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        (; narr = narrayeqs_interior(sys), n = length(get_eqs(sys)))
    end
    @test counts[1].narr == 10
    @test counts[1].n == counts[2].n

    disc = MOLFiniteDifference([x => 1 / 8, y => 1 / 8], t)
    sol = solve(
        ode_discretize(pdesys, disc), Rodas4();
        reltol = 1.0e-10, abstol = 1.0e-10, saveat = 0.5
    )
    @test successful_retcode(sol)
end

@testset "1D two-domain interface, linear diffusion" begin
    # Taps that leave one domain land in the other variable's array. Lower wrap
    # uses the destination length, so n1 ≠ n2 is the case same-n periodic
    # arithmetic would get wrong. Equation count does not grow with the grid.
    @parameters t x1 x2
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)
    Dxx1 = Dx1^2
    Dxx2 = Dx2^2

    eqs = [Dt(c1(t, x1)) ~ Dxx1(c1(t, x1)), Dt(c2(t, x2)) ~ Dxx2(c2(t, x2))]
    bcs = [
        c1(0, x1) ~ -x1 * (x1 - 1) * sin(x1),
        c2(0, x2) ~ -x2 * (x2 - 1) * sin(x2),
        c1(t, 0) ~ 0.0,
        c1(t, 0.5) ~ c2(t, 0.5),
        -Dx1(c1(t, 0.5)) ~ -Dx2(c2(t, 0.5)),
        c2(t, 1.5) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.5),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [c1(t, x1), c2(t, x2)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x1 => 0.05, x2 => 0.05], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 2

    counts = map([0.05, 0.025]) do dx
        disc = MOLFiniteDifference([x1 => dx, x2 => dx], t)
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test counts[1] == counts[2]
end

@testset "1D nonlinear laplacian (u coefficient)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ Dx(u(t, x) * Dx(u(t, x)))
    bcs = [u(0, x) ~ 1.0 + sinpi(x) / 2, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # The half-offset coefficient expression is translation invariant over the core, so
    # the interior collapses to one array equation (issue #623).
    @test narrayeqs_interior(sys_arr) == 1

    # and the equation count does not grow with the grid
    counts = map([21, 41]) do n
        disc = MOLFiniteDifference(
            [x => 1 / (n - 1)], t
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test counts[1] == counts[2]
end

@testset "1D nonlinear laplacian against an analytic solution" begin
    # test/Nonlinear_Diffusion Test 00 (doi:10.1016/j.camwa.2006.12.077):
    # Dt(u) ~ Dx(u^-1 Dx(u)), exact solution 2(1 + t)/(1 + x)^2.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    analytic(t, x) = 2.0 * (1.0 + t) / (1.0 + x)^2
    eq = Dt(u(t, x)) ~ Dx(u(t, x)^(-1) * Dx(u(t, x)))
    bcs = [
        u(0, x) ~ analytic(0.0, x),
        u(t, 0) ~ analytic(t, 0.0),
        u(t, 2) ~ analytic(t, 2.0),
    ]
    domains = [t ∈ Interval(0.0, 2.0), x ∈ Interval(0.0, 2.0)]
    @named pdesys = PDESystem([eq], bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.04], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 1

    xdisc = sol_arr[x]
    exact = [analytic(sol_arr[t][end], xi) for xi in xdisc]
    @test sol_arr[u(t, x)][end, :] ≈ exact atol = 0.1
end

@testset "1D nonlinear laplacian, coefficient depending on x" begin
    # An independent variable in the coefficient becomes numerically interpolated grid
    # values at the half-offset points.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ Dx((1 + x) * u(t, x) * Dx(u(t, x)))
    bcs = [u(0, x) ~ 1.0 + sinpi(x) / 2, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D nonlinear laplacian, division forms" begin
    @parameters t x p
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    bcs = [u(0, x) ~ 1.0 + sinpi(x) / 2, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]

    # A divided coefficient, Dx(Dx(u)/a(u))
    eq = Dt(u(t, x)) ~ Dx(Dx(u(t, x)) / u(t, x))
    @named pdesys_div = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    sol_arr, sys_arr = solve_discretized(pdesys_div, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # A grid-constant prefactor and a parameter divisor on the whole laplacian
    eq = Dt(u(t, x)) ~ 3.0 * Dx(u(t, x) * Dx(u(t, x))) / p
    @named pdesys_pre = PDESystem(eq, bcs, domains, [t, x], [u(t, x)], [p => 2.0])
    sol_arr, sys_arr = solve_discretized(pdesys_pre, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D nonlinear laplacian, grid-varying factor multiplying the laplacian" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    bcs = [u(0, x) ~ 1.0 + sinpi(x) / 2, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]

    eqs = [
        # An independent variable factor
        Dt(u(t, x)) ~ x * Dx(u(t, x)^2 * Dx(u(t, x))),
        # A dependent variable factor
        Dt(u(t, x)) ~ u(t, x) * Dx(u(t, x)^2 * Dx(u(t, x))),
        # A factor on the divided-coefficient form
        Dt(u(t, x)) ~ x * Dx(Dx(u(t, x)) / u(t, x)),
        # A grid-varying factor together with a grid-varying divisor
        Dt(u(t, x)) ~ (1 + x) * Dx(u(t, x)^2 * Dx(u(t, x))) / (2 + x),
    ]
    for eq in eqs
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
        sol_arr, _ = solve_discretized(pdesys, [x => 0.05], t)
        @test SciMLBase.successful_retcode(sol_arr)
    end
end

@testset "1D nonlinear laplacian, fourth order approximation" begin
    # Band regression guard: at order 4 the half-offset operators are wider than the
    # central second difference `d_orders` reports, so the core must shrink accordingly.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ Dx(u(t, x) * Dx(u(t, x)))
    bcs = [u(0, x) ~ 1.0 + sinpi(x) / 2, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.05], t; disc_kwargs = (; approx_order = 4)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D nonlinear laplacian, periodic BCs" begin
    # In a periodic direction the core spans the whole interior except the points whose
    # slices would straddle the seam.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ Dx(u(t, x) * Dx(u(t, x)))
    bcs = [u(0, x) ~ 1.5 + sinpi(2x) / 2, u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D nonlinear laplacian on a nonuniform grid" begin
    # Half-offset interior weights vary per point and enter as numeric coefficient
    # vectors.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ Dx(u(t, x) * Dx(u(t, x)))
    bcs = [u(0, x) ~ 1.0 + sinpi(x) / 2, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    sol_arr, sys_arr = solve_discretized(pdesys, [x => gridvec], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "2D nonlinear laplacian" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)

    eq = Dt(u(t, x, y)) ~ Dx(u(t, x, y) * Dx(u(t, x, y))) +
        Dy(u(t, x, y) * Dy(u(t, x, y)))
    bcs = [
        u(0, x, y) ~ 1.0 + sinpi(x) * sinpi(y) / 2,
        u(t, 0, y) ~ 1.0, u(t, 1, y) ~ 1.0,
        u(t, x, 0) ~ 1.0, u(t, x, 1) ~ 1.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.025), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # Core 4:9 and boundary layers 2, 3, 10 per direction: 16 boxes, of which the nine
    # where two layers cross are single points.
    @test narrayeqs_interior(sys_arr) == 7
end

@testset "Nonlinear laplacian, coefficient varying over the grid, is independent of resolution" begin
    # Every point next to a boundary has its own coefficient value there, so pointwise
    # equations for those layers would never merge and would grow with the faces.
    @parameters t x y z
    @variables u(..)
    Dt = Differential(t)
    I = Interval(0.0, 1.0)

    k2 = 1 + 0.5 * sin(x) * cos(y)
    U = u(t, x, y)
    eq2 = Dt(U) ~ sum(D -> D(k2 * D(U)), Differential.([x, y])) + 1.0
    bcs2 = [
        u(0, x, y) ~ 0.0, u(t, 0, y) ~ 0.0, Differential(x)(u(t, 1, y)) ~ 0.0,
        Differential(y)(u(t, x, 0)) ~ 0.0, Differential(y)(u(t, x, 1)) ~ 0.0,
    ]
    @named sys2 = PDESystem([eq2], bcs2, [t ∈ I, x ∈ I, y ∈ I], [t, x, y], [U])

    k3 = 1 + 0.5 * sin(x) * cos(y) * sin(z)
    V = u(t, x, y, z)
    eq3 = Dt(V) ~ sum(D -> D(k3 * D(V)), Differential.([x, y, z])) + 1.0
    bcs3 = [
        u(0, x, y, z) ~ 0.0, u(t, 0, y, z) ~ 0.0, u(t, 1, y, z) ~ 0.0,
        u(t, x, 0, z) ~ 0.0, u(t, x, 1, z) ~ 0.0,
        u(t, x, y, 0) ~ 0.0, u(t, x, y, 1) ~ 0.0,
    ]
    @named sys3 = PDESystem(
        [eq3], bcs3, [t ∈ I, x ∈ I, y ∈ I, z ∈ I], [t, x, y, z], [V]
    )

    uniform(n) = 1 / n
    stretched(n) = collect(range(0.0, 1.0, n + 1)) .^ 1.3
    for (sys, xs, grid, ns, approx_order) in (
            (sys2, [x, y], uniform, (8, 12), 2),
            (sys2, [x, y], stretched, (8, 12), 2),
            (sys2, [x, y], uniform, (12, 16), 4),
            (sys3, [x, y, z], uniform, (6, 8), 2),
        )
        coarse, fine = map(ns) do n
            disc = MOLFiniteDifference([v => grid(n) for v in xs], t; approx_order)
            disc_sys, _ = symbolic_discretize(sys, disc)
            # Sizes of the array equations only: in a single-point equation a boundary weight
            # that is zero up to roundoff drops out on some nonuniform grids and not on others.
            (length(get_eqs(disc_sys)), _interior_treesize(disc_sys))
        end
        @test coarse == fine
    end

    # Literals, irrationals and parameters in the coefficient stay one broadcast each, and
    # at fourth order the centered difference has boundary layers of its own.
    @parameters a
    for (c, approx_order, ns) in (
            (1 + sin(π * x) * cos(y), 2, (8, 12)), (1 + a * sin(x) * cos(y), 2, (8, 12)),
            (1 + x, 4, (12, 16)),
        )
        eq = Dt(U) ~ Differential(x)(c * Differential(x)(U)) + (Differential(y)^2)(U)
        @named sys = PDESystem(
            [eq], bcs2, [t ∈ I, x ∈ I, y ∈ I], [t, x, y], [U], [a];
            initial_conditions = Dict(a => 0.5)
        )
        coarse, fine = map(ns) do n
            disc = MOLFiniteDifference([x => 1 / n, y => 1 / n], t; approx_order)
            disc_sys, _ = symbolic_discretize(sys, disc)
            (length(get_eqs(disc_sys)), _interior_treesize(disc_sys))
        end
        @test coarse == fine
    end

    laplacian = Differential(x)(k2 * Differential(x)(U))
    for (rhs, dx) in (
            # Too few points in x for any to be clear of the boundary stencils
            (laplacian + (Differential(y)^2)(U), 1 / 4),
            # A derivative that vanishes from the equation if the laplacian is taken as zero
            (-(Differential(y)^2)(U) / laplacian, 1 / 8),
        )
        @named sys = PDESystem(
            [Dt(U) ~ rhs], bcs2, [t ∈ I, x ∈ I, y ∈ I], [t, x, y], [U]
        )
        counts = map((10, 16)) do n
            disc = MOLFiniteDifference([x => dx, y => 1 / n], t)
            length(get_eqs(first(symbolic_discretize(sys, disc))))
        end
        @test counts[1] == counts[2]
    end
end

@testset "Nonlinear laplacian residuals equal the pointwise scheme's" begin
    @parameters t x y p a
    @variables u(..) v(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    Dxx = Dx^2
    Dyy = Dy^2
    U = u(t, x, y)
    V = v(t, x, y)
    I = Interval(0.0, 1.0)
    profile(w, x, y) = x^3 + w * sin(1 + 2x + 3y)
    boundary(f, w) = [
        f(0, x, y) ~ profile(w, x, y), f(t, 0, y) ~ profile(w, 0, y),
        f(t, 1, y) ~ profile(w, 1, y), f(t, x, 0) ~ profile(w, x, 0),
        f(t, x, 1) ~ profile(w, x, 1),
    ]
    bcs = vcat(boundary(u, 0.3), boundary(v, 0.7))

    # Rates at the initial condition, by state. The array form has no transverse derivative
    # in a coefficient, so a term holding one, scaled by zero, makes `pointwise` the
    # pointwise scheme throughout.
    function rates(rhs, dxs; pointwise, approx_order)
        pointwise && (rhs += p * Dx(Dyy(U) * Dx(U)))
        @named sys = PDESystem(
            [Dt(U) ~ rhs, Dt(V) ~ Dxx(V) + Dyy(V)], bcs, [t ∈ I, x ∈ I, y ∈ I],
            [t, x, y], [U, V], [p, a];
            initial_conditions = Dict(p => 0.0, a => 0.7)
        )
        disc = MOLFiniteDifference(dxs, t; approx_order)
        pointwise || @test narrayeqs_interior(first(symbolic_discretize(sys, disc))) > 1
        prob = ode_discretize(sys, disc)
        du = prob.f(prob.u0, prob.p, 0.0)
        return Dict(string.(unknowns(prob.f.sys)) .=> du)
    end
    function agree(rhs, dxs, keep = Returns(true); approx_order = 2)
        array = rates(rhs, dxs; pointwise = false, approx_order)
        reference = rates(rhs, dxs; pointwise = true, approx_order)
        @test keys(array) == keys(reference)
        states = filter(keep, collect(keys(reference)))
        @test !isempty(states)
        @test [array[k] for k in states] ≈ [reference[k] for k in states] rtol = 1.0e-10
    end

    square = [x => 0.1, y => 0.1]
    k = 1 + a * sin(π * x) * cos(y)
    agree(Dx((k * U + Dx(U)^2 + Dx(V)) * Dx(U)) + Dyy(U), square)
    agree(Dx((k + V^2) * Dx(U)) + Dy((k + Dy(V)) * Dy(U)), square)
    agree(Dx(k * Dx(U)) + Dyy(U), [x => 0.25, y => 0.1])
    agree(Dx((1 + x) * Dx(U)) + Dyy(U), square; approx_order = 4)

    # With a second derivative in the coefficient only the frame is pointwise, the core
    # uses the half-offset stencil: compare the layers next to a boundary in x.
    inframe(name) = parse(Int, match(r"\[(\d+),", name)[1]) in (2, 3, 10)
    agree(Dx((1 + Dxx(U) + Dxx(V)) * Dx(U)) + Dxx(U) + Dyy(U), square, inframe)
end

@testset "Boundary layers next to a two-domain interface match the pointwise scheme" begin
    # At six points a fourth order one-sided stencil at the far end reaches the interface
    # point, which the pointwise scheme reads from its own domain. The state is
    # discontinuous across the interface, so reading the other domain would show.
    @parameters t x1 x2 y p
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dy = Differential(y)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)
    C1 = c1(t, x1, y)
    C2 = c2(t, x2, y)
    bcs = [
        c1(0, x1, y) ~ 0.0, c2(0, x2, y) ~ 0.0,
        c1(t, 0, y) ~ 0.0, c2(t, 1, y) ~ 0.0,
        c1(t, 0.5, y) ~ c2(t, 0.5, y), Dx1(c1(t, 0.5, y)) ~ Dx2(c2(t, 0.5, y)),
        c1(t, x1, 0) ~ 0.0, c1(t, x1, 1) ~ 0.0, c2(t, x2, 0) ~ 0.0, c2(t, x2, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 1.0), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0),
        y ∈ Interval(0.0, 1.0),
    ]
    # Sorted: the two forms order their equations differently. The zero term with a
    # transverse derivative in its coefficient forces the pointwise scheme.
    function residual(rhs, approx_order; pointwise)
        zero_term(C, Dx) = pointwise ? p * Dy((Dx^2)(C) * Dy(C)) : 0
        @named sys = PDESystem(
            [
                Dt(C1) ~ rhs(C1, Dx1) + zero_term(C1, Dx1),
                Dt(C2) ~ rhs(C2, Dx2) + zero_term(C2, Dx2),
            ],
            bcs, domains, [t, x1, x2, y], [C1, C2], [p];
            initial_conditions = Dict(p => 0.0)
        )
        disc = MOLFiniteDifference([x1 => 0.1, x2 => 0.1, y => 0.1], t; approx_order)
        prob = discretize(sys, disc; fallback = false)
        n = length(prob.u0)
        out = zeros(n)
        prob.f(out, [cos(2i) for i in 1:n], [sin(3i) for i in 1:n], prob.p, 0.3)
        return sort(out), length(equations(prob.f.sys))
    end
    for (rhs, approx_order) in (
            ((C, Dx) -> (Dx^2)(C) + Dy((1 + y) * Dy(C)), 4),
            ((C, Dx) -> Dx((1 + y) * Dx(C)) + Dy((1 + y) * Dy(C)), 2),
        )
        array, narray = residual(rhs, approx_order; pointwise = false)
        reference, npoint = residual(rhs, approx_order; pointwise = true)
        @test array ≈ reference rtol = 1.0e-12
        @test narray < npoint
    end
end

@testset "Coefficient parameters stay live in the array residual" begin
    @parameters t x y a b[1:2]
    @variables u(..)
    Dx = Differential(x)
    Dy = Differential(y)
    U = u(t, x, y)
    I = Interval(0.0, 1.0)
    c = 1 + a * sin(x) * cos(y) + b[1] * x + b[2] * y
    eq = Differential(t)(U) ~ Dx(c * Dx(U)) + Dy(c * Dy(U))
    bcs = [
        u(0, x, y) ~ 0.0, u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    function build(aval, bval)
        @named sys = PDESystem(
            [eq], bcs, [t ∈ I, x ∈ I, y ∈ I], [t, x, y], [U], [a, b];
            initial_conditions = Dict(a => aval, b => bval)
        )
        return discretize(
            sys, MOLFiniteDifference([x => 0.1, y => 0.1], t); fallback = false
        )
    end
    prob = build(0.7, [0.3, 0.4])
    @test prob isa DAEProblem
    state = [sin(3i) for i in eachindex(prob.u0)]
    rate = [cos(2i) for i in eachindex(prob.u0)]
    residual(q) = (r = similar(q.u0); q.f(r, rate, state, q.p, 0.3); r)

    before = residual(prob)
    for (aval, bval) in ((1.3, [0.3, 0.4]), (0.7, [0.5, 0.2]), (1.3, [0.5, 0.2]))
        changed = residual(remake(prob; p = [a => aval, b => bval]))
        @test changed ≈ residual(build(aval, bval)) rtol = 1.0e-12
        @test !isapprox(changed, before; rtol = 1.0e-3)
    end
end

@testset "Nonlinear laplacian boundary layers match the 1D scheme" begin
    # In 1D the layers next to a boundary are single points, discretized by the pointwise
    # scheme. A 2D problem uniform in the other direction must reproduce them.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    I = Interval(0.0, 1.0)
    T = Interval(0.0, 0.05)
    k(w) = 1 + 0.5 * sin(3w)

    @named sys1 = PDESystem(
        [Dt(u(t, x)) ~ Dx(k(x) * Dx(u(t, x))) + 1.0],
        [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        [t ∈ T, x ∈ I], [t, x], [u(t, x)]
    )
    U = u(t, x, y)
    along_x = (
        Dt(U) ~ Dx(k(x) * Dx(U)) + Dy(k(x) * Dy(U)) + 1.0,
        [
            u(0, x, y) ~ sinpi(x), u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
            Dy(u(t, x, 0)) ~ 0.0, Dy(u(t, x, 1)) ~ 0.0,
        ],
    )
    along_y = (
        Dt(U) ~ Dx(k(y) * Dx(U)) + Dy(k(y) * Dy(U)) + 1.0,
        [
            u(0, x, y) ~ sinpi(y), u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
            Dx(u(t, 0, y)) ~ 0.0, Dx(u(t, 1, y)) ~ 0.0,
        ],
    )
    stretched = collect(range(0.0, 1.0, 13)) .^ 1.3
    for (grid, approx_order) in ((stretched, 2), (1 / 12, 4))
        disc_kwargs = (; approx_order)
        sol1, _ = solve_discretized(sys1, [x => grid], t; disc_kwargs)
        reference = sol1[u(t, x)][end, :]
        for (dim, (eq, bcs)) in enumerate((along_x, along_y))
            @named sys = PDESystem([eq], bcs, [t ∈ T, x ∈ I, y ∈ I], [t, x, y], [U])
            sol, _ = solve_discretized(sys, [x => grid, y => grid], t; disc_kwargs)
            final = sol[U][end, :, :]
            for line in eachslice(final; dims = 3 - dim)
                # Free-standing corners are not part of the scheme.
                @test line[2:(end - 1)] ≈ reference[2:(end - 1)] rtol = 1.0e-7
            end
        end
    end
end

# A callable diffusion coefficient stays in array form: inside `Dx(a Dx(u))` it is
# evaluated on the half-point slices, in front of `Dxx(u)` on the interior.
coef_linear(u, θ) = 1 + θ[1] * u
@register_symbolic coef_linear(u, θ::AbstractVector)

@testset "Callable diffusion coefficients" begin
    @parameters t x
    @parameters θ[1:2] = [0.5, 0.0]
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    disc = MOLFiniteDifference([x => 0.05], t)
    solve_tight(prob) = solve(prob; abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.02)
    function system(rhs, name)
        return PDESystem(Dt(u(t, x)) ~ rhs, bcs, domains, [t, x], [u(t, x)], [θ]; name)
    end
    nscalar_interior(sys) = count(!isarrayeq, filter(isinterioreq, get_eqs(sys)))

    a_call = coef_linear(u(t, x), θ)
    a_sym = 1 + θ[1] * u(t, x)
    ax_call = 1 + vecfn_prod([u(t, x), x], θ)
    ax_sym = 1 + θ[1] * u(t, x) * x
    # (callable form, symbolic form, function in the interior equation)
    cases = (
        (Dx(a_call * Dx(u(t, x))), Dx(a_sym * Dx(u(t, x))), "array_map_callable("),
        (a_call * Dxx(u(t, x)), a_sym * Dxx(u(t, x)), "array_map_callable("),
        (
            Dx(ax_call * Dx(u(t, x))), Dx(ax_sym * Dx(u(t, x))),
            "array_map_callable_stacked(",
        ),
    )
    for (rhs_call, rhs_sym, fname) in cases
        pdesys = system(rhs_call, :callable)
        sys, _ = symbolic_discretize(pdesys, disc)
        @test narrayeqs_interior(sys) == 1
        int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
        @test occursin(fname, string(int_eq))
        # Frame points stay pointwise; their count does not grow with the grid.
        sys_fine, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => 0.025], t))
        @test nscalar_interior(sys_fine) == nscalar_interior(sys)
        sol = solve_tight(discretize(pdesys, disc))
        sol_ref = solve_tight(discretize(system(rhs_sym, :symbolic), disc))
        @test successful_retcode(sol)
        @test maximum(abs.(sol[u(t, x)] .- sol_ref[u(t, x)])) < 1.0e-8
    end
    # compiled ODE path
    pdesys = system(Dx(a_call * Dx(u(t, x))), :callable_ode)
    sol_ode = solve(
        ode_discretize(pdesys, disc), Rodas4();
        abstol = 1.0e-10, reltol = 1.0e-10, saveat = 0.02
    )
    sol_ref = solve_tight(discretize(system(Dx(a_sym * Dx(u(t, x))), :symbolic_ode), disc))
    @test successful_retcode(sol_ode)
    @test maximum(abs.(sol_ode[u(t, x)] .- sol_ref[u(t, x)])) < 1.0e-6
end

@testset "1D spherical laplacian" begin
    # Cardinalization rewrites Dt(u) ~ Dr(r^2*Dr(u))/r^2 with a Mul numerator, the shape
    # the pointwise path discretizes through the nonlinear laplacian rules: r^2 enters at
    # the half-offset points, the outer r^-2 as a broadcast division by the grid values.
    @parameters t r
    @variables u(..)
    Dt = Differential(t)
    Dr = Differential(r)

    # MMS as in Diffusion Test 07: u = exp(-t)sin(r)/r, satisfies Dr(u(t, 0)) = 0.
    u_exact = (r, t) -> exp(-t) * sin(r) / r
    eq = Dt(u(t, r)) ~ Dr(r^2 * Dr(u(t, r))) / r^2
    bcs = [
        u(0, r) ~ sin(r) / r,
        Dr(u(t, 0)) ~ 0.0,
        u(t, 1) ~ exp(-t) * sin(1.0),
    ]
    domains = [t ∈ Interval(0.0, 1.0), r ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, r], [u(t, r)])

    sol_arr, sys_arr = solve_discretized(pdesys, [r => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    rdisc = sol_arr[r][2:(end - 1)]
    for (i, ti) in enumerate(sol_arr[t])
        @test sol_arr[u(t, r)][i, 2:(end - 1)] ≈ u_exact.(rdisc, ti) atol = 0.05
    end

    # and the equation count does not grow with the grid
    counts = map([21, 41]) do n
        disc = MOLFiniteDifference(
            [r => 1 / (n - 1)], t
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test counts[1] == counts[2]
end

@testset "1D spherical laplacian, fourth order approximation" begin
    @parameters t r
    @variables u(..)
    Dt = Differential(t)
    Dr = Differential(r)

    eq = Dt(u(t, r)) ~ Dr(r^2 * Dr(u(t, r))) / r^2
    bcs = [
        u(0, r) ~ sin(r) / r,
        Dr(u(t, 0)) ~ 0.0,
        u(t, 1) ~ exp(-t) * sin(1.0),
    ]
    domains = [t ∈ Interval(0.0, 1.0), r ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, r], [u(t, r)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [r => 0.1], t; disc_kwargs = (; approx_order = 4)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D spherical laplacian with a constant prefactor" begin
    # Diffusion Test 08: 4/r^2 * Dr(r^2 * Dr(u)), the prefactor rides along as a
    # grid-constant factor of the divided nonlinear laplacian.
    @parameters t r
    @variables u(..)
    Dt = Differential(t)
    Dr = Differential(r)

    u_exact = (r, t) -> exp(-4t) * sin(r) / r
    eq = Dt(u(t, r)) ~ 4 / r^2 * Dr(r^2 * Dr(u(t, r)))
    bcs = [
        u(0, r) ~ sin(r) / r,
        Dr(u(t, 0)) ~ 0.0,
        u(t, 1) ~ exp(-4t) * sin(1.0),
    ]
    domains = [t ∈ Interval(0.0, 1.0), r ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, r], [u(t, r)])

    sol_arr, sys_arr = solve_discretized(pdesys, [r => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    rdisc = sol_arr[r][2:(end - 1)]
    for (i, ti) in enumerate(sol_arr[t])
        @test sol_arr[u(t, r)][i, 2:(end - 1)] ≈ u_exact.(rdisc, ti) atol = 0.05
    end
end

@testset "1D spherical laplacian, bare divided term uses the spherical scheme" begin
    # With the laplacian written on the lhs the cardinalized numerator stays bare (no
    # Mul), the one shape where the scalar spherical scheme wins over the nonlinear
    # laplacian rules; the slice form mirrors `spherical_diffusion`.
    @parameters t r
    @variables u(..)
    Dt = Differential(t)
    Dr = Differential(r)

    eq = Dr(r^2 * Dr(u(t, r))) / r^2 ~ Dt(u(t, r))
    bcs = [
        u(0, r) ~ sin(r) / r,
        Dr(u(t, 0)) ~ 0.0,
        u(t, 1) ~ exp(-t) * sin(1.0),
    ]
    domains = [t ∈ Interval(0.0, 1.0), r ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, r], [u(t, r)])

    sol_arr, sys_arr = solve_discretized(pdesys, [r => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "1D spherical laplacian, grid-varying factor multiplying the laplacian" begin
    @parameters t r
    @variables u(..)
    Dt = Differential(t)
    Dr = Differential(r)

    bcs = [
        u(0, r) ~ sin(r) / r,
        Dr(u(t, 0)) ~ 0.0,
        u(t, 1) ~ exp(-t) * sin(1.0),
    ]
    domains = [t ∈ Interval(0.0, 1.0), r ∈ Interval(0.0, 1.0)]

    eqs = [
        # An independent variable factor
        Dt(u(t, r)) ~ (1 + r) * Dr(r^2 * Dr(u(t, r))) / r^2,
        # A dependent variable factor
        Dt(u(t, r)) ~ u(t, r) * Dr(r^2 * Dr(u(t, r))) / r^2,
    ]
    for eq in eqs
        @named pdesys = PDESystem(eq, bcs, domains, [t, r], [u(t, r)])
        sol_arr, _ = solve_discretized(pdesys, [r => 0.1], t)
        @test SciMLBase.successful_retcode(sol_arr)
    end
end

@testset "1D spherical laplacian on a nonuniform grid" begin
    # Bare form: the spherical scheme's centered first derivative takes per-point
    # numeric weights on nonuniform grids.
    @parameters t r
    @variables u(..)
    Dt = Differential(t)
    Dr = Differential(r)

    eq = Dr(r^2 * Dr(u(t, r))) / r^2 ~ Dt(u(t, r))
    bcs = [
        u(0, r) ~ sin(r) / r,
        Dr(u(t, 0)) ~ 0.0,
        u(t, 1) ~ exp(-t) * sin(1.0),
    ]
    domains = [t ∈ Interval(0.0, 1.0), r ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, r], [u(t, r)])

    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    sol_arr, sys_arr = solve_discretized(pdesys, [r => gridvec], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Fallback: grid-varying factor multiplying a nonlinear laplacian" begin
    # The pointwise path leaves such factors undiscretized (a pre-existing pointwise-path
    # bug), so no slice form can reproduce it; the equation stays pointwise for parity.
    # Symbolic level only: the scalar result does not simulate.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ x * Dx(u(t, x)^2 * Dx(u(t, x)))
    bcs = [u(0, x) ~ 1.0 + sinpi(x) / 2, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    lenient = MOLFiniteDifference(
        [x => 0.05], t
    )
    sys, _ = symbolic_discretize(pdesys, lenient)
    @test narrayeqs_interior(sys) == 0
end

@testset "WENO advection on a uniform grid" begin
    # The taps are fixed offsets, so the scheme traces once; the solution-dependent
    # weights broadcast elementwise.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -Dx(u(t, x))
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # the scheme is traced once, so the equation count is resolution independent
    counts = map([51, 101]) do n
        disc = MOLFiniteDifference(
            [x => 1 / (n - 1)], t; advection_scheme = WENOScheme(),

        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test counts[1] == counts[2]
end

@testset "WENO advection with a coefficient and diffusion" begin
    # The scheme replaces the bare `Dx(u)`; coefficients and other derivatives
    # broadcast on.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ -(1.0 + x) * Dx(u(t, x)) + 0.05 * Dxx(u(t, x))
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "WENO advection with periodic boundaries" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -Dx(u(t, x))
    bcs = [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # one array equation for the points whose taps do not wrap, the rest pointwise
    @test narrayeqs_interior(sys_arr) == 1

    # the number of wrap points is fixed by the stencil, so the equation count is
    # resolution independent
    counts = map([51, 101]) do n
        disc = MOLFiniteDifference(
            [x => 1 / (n - 1)], t; advection_scheme = WENOScheme(),

        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test counts[1] == counts[2]

    # a periodic nonuniform direction goes through the coefficient split: seam windows
    # take the periodically shifted coordinates `bcoord` produces, so parity is bitwise
    gridvec = [0.5 * (1 - cospi(i / 50)) for i in 0:50]
    solp_arr, sysp_arr = solve_discretized(
        pdesys, [x => gridvec], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test solp_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sysp_arr) == 1

    # resolution independence holds on the periodic nonuniform path too
    pcounts = map([40, 80]) do n
        disc = MOLFiniteDifference(
            [x => [0.5 * (1 - cospi(i / n)) for i in 0:n]], t;
            advection_scheme = WENOScheme()
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test pcounts[1] == pcounts[2]
end

@testset "WENO advection on a nonuniform grid (coefficient split)" begin
    # Coordinate arithmetic sits in numeric per-point slots (`array_scheme_split`), so
    # the kernel traces once and the solutions agree bitwise, like the uniform case.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -Dx(u(t, x))
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    gridvec = [0.5 * (1 - cospi(i / 40)) for i in 0:40]
    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => gridvec], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # the kernel is traced once, so the equation count is resolution independent
    counts = map([40, 80]) do n
        disc = MOLFiniteDifference(
            [x => [0.5 * (1 - cospi(i / n)) for i in 0:n]], t;
            advection_scheme = WENOScheme(),

        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    @test counts[1] == counts[2]
end

@testset "Nonuniform WENO coefficient split reproduces the scalar trace" begin
    # Acceptance criterion of the split: substituting the numeric slots into the traced
    # kernel must be symbolically identical (`isequal`) to the scalar core's trace on
    # the same window — identical expressions compile to identical code, hence bitwise
    # parity. Breaks visibly if SymbolicUtils canonicalization ever changes.
    ε = 1.0e-6
    usyms = [Symbolics.variable(:u, i) for i in 1:5]
    split = MethodOfLines.array_scheme_split(WENOScheme())
    @test split !== nothing
    csyms = [Symbolics.variable(:c, i) for i in 1:split.nslots]
    traced = split.apply(usyms, [ε], 0.0, csyms)

    # Deterministic grid-window families: smooth cosine stretching, geometric
    # stretching, jittered spacing, abrupt step-size changes.
    function window(family, trial)
        h = 0.03
        steps = if family == 1
            full = [0.5 * (1 - cospi(i / 24)) for i in 0:24]
            return full[trial:(trial + 4)]
        elseif family == 2
            r = 1.05 + 0.1 * trial
            [h * r^k for k in 0:3]
        elseif family == 3
            [h * (1 + 0.4 * sin(3.7 * k + trial)) for k in 0:3]
        else
            [isodd(k + trial) ? h : (1 + trial / 2) * h for k in 0:3]
        end
        return vcat(0.0, cumsum(steps)) .+ 0.01 * trial
    end
    for family in 1:4, trial in 1:10
        x = window(family, trial)
        @assert all(>(0), diff(x))
        c = split.coeffs(x)
        applied = Symbolics.substitute(traced, Dict(csyms .=> c))
        core = MethodOfLines._weno_f_nonuniform_core(usyms, ε, x, Val(3))
        @test isequal(Symbolics.unwrap(applied), Symbolics.unwrap(core))

        # and the kernels evaluate numerically like the core
        uvals = [sin(1.3 * k + family) + 0.01 * trial for k in 1:5]
        a = split.apply(uvals, [ε], 0.0, c)
        b = MethodOfLines._weno_f_nonuniform_core(uvals, ε, x, Val(3))
        @test isapprox(a, b; rtol = 1.0e-13)
    end

    # seam windows of a periodic direction: exactly the coordinates
    # `array_periodic_coord` hands to `coeffs` near either end
    n = 17
    pgrid = [0.5 * (1 - cospi(i / (n - 1))) for i in 0:(n - 1)] .+ 0.25
    for center in (1, 2, 3, n - 1, n)
        x = [MethodOfLines.array_periodic_coord(pgrid, center + k, n) for k in -2:2]
        @assert all(>(0), diff(x))
        c = split.coeffs(x)
        applied = Symbolics.substitute(traced, Dict(csyms .=> c))
        core = MethodOfLines._weno_f_nonuniform_core(usyms, ε, x, Val(3))
        @test isequal(Symbolics.unwrap(applied), Symbolics.unwrap(core))
    end
end

@testset "Nonuniform WENO: diffusion, coupling, minimal grid" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    cosgrid(n) = [0.5 * (1 - cospi(i / n)) for i in 0:n]

    # WENO and a nonuniform central difference in the same equation
    @named advdiff = PDESystem(
        Dt(u(t, x)) ~ -Dx(u(t, x)) + 0.05 * Dxx(u(t, x)),
        [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        domains, [t, x], [u(t, x)]
    )
    sol_arr, sys_arr = solve_discretized(
        advdiff, [x => cosgrid(40)], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # coupled system: one trace per equation; coupling terms reorder one addition, so
    # parity is to reassociation level (measured ~1e-18) rather than bitwise
    @named coupled = PDESystem(
        [
            Dt(u(t, x)) ~ -Dx(u(t, x)) + 0.1 * v(t, x),
            Dt(v(t, x)) ~ -Dx(v(t, x)) - 0.1 * u(t, x),
        ],
        [
            u(0, x) ~ exp(-100 * (x - 0.3)^2), v(0, x) ~ exp(-100 * (x - 0.6)^2),
            u(t, 0) ~ 0.0, u(t, 1) ~ 0.0, v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
        ],
        domains, [t, x], [u(t, x), v(t, x)]
    )
    solc_arr, sysc_arr = solve_discretized(
        coupled, [x => cosgrid(40)], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test solc_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sysc_arr) == 2

    # smallest representable grid (n = 7: three-point core, frame at 2 and 6)
    @named adv = PDESystem(
        Dt(u(t, x)) ~ -Dx(u(t, x)),
        [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        domains, [t, x], [u(t, x)]
    )
    sol7_arr, sys7_arr = solve_discretized(
        adv, [x => cosgrid(6)], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test sol7_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys7_arr) == 1
end

@testset "Periodic nonuniform WENO: minimal grid, guards" begin
    @parameters t x y
    @variables u(..) w(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dy = Differential(y)
    cosgrid(n) = [0.5 * (1 - cospi(i / n)) for i in 0:n]
    dom1 = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]

    # Multi-dimensional systems eagerly build mixed-derivative stencils in the scalar
    # path, which reject nonuniform interfaces; the array path builds mixed rules only
    # for the mixed terms present in the equation, so it covers this system while the
    # pointwise path has no reference to match. Accuracy is checked against the exact
    # advection solution instead.
    dom2 = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    bcs2 = [
        w(0, x, y) ~ sinpi(2x) * exp(-100 * (y - 0.4)^2),
        w(t, 0, y) ~ w(t, 1, y), w(t, x, 0) ~ 0.0, w(t, x, 1) ~ 0.0,
    ]
    @named pdesys2 = PDESystem(
        Dt(w(t, x, y)) ~ -Dx(w(t, x, y)) - Dy(w(t, x, y)),
        bcs2, dom2, [t, x, y], [w(t, x, y)]
    )
    sol2, sys2 = solve_discretized(
        pdesys2, [x => cosgrid(20), y => 0.05], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    interior2 = filter(isinterioreq, get_eqs(sys2))
    @test !isempty(interior2) && all(isarrayeq, interior2)
    @test sol2.retcode == SciMLBase.ReturnCode.Success
    xs2, ys2, T2 = sol2[x], sol2[y], sol2[t][end]
    exact2 = [
        sinpi(2 * (xi - T2)) * exp(-100 * (yi - T2 - 0.4)^2) for xi in xs2, yi in ys2
    ]
    @test maximum(abs.(sol2[w(t, x, y)][end, :, :] .- exact2)) < 0.1

    # a mixed term reaching along the periodic nonuniform direction has no slice form
    @named pdesys2m = PDESystem(
        Dt(w(t, x, y)) ~ -Dx(w(t, x, y)) - Dy(w(t, x, y)) + 0.01 * Dx(Dy(w(t, x, y))),
        bcs2, dom2, [t, x, y], [w(t, x, y)]
    )
    @test_throws AssertionError symbolic_discretize(
        pdesys2m,
        MOLFiniteDifference(
            [x => cosgrid(20), y => 0.05], t; advection_scheme = WENOScheme()
        )
    )

    # smallest grid the boundary extrapolator admits (7 points); every window wraps
    @named adv = PDESystem(
        Dt(u(t, x)) ~ -Dx(u(t, x)),
        [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)],
        dom1, [t, x], [u(t, x)]
    )
    sol7_arr, sys7_arr = solve_discretized(
        adv, [x => cosgrid(6)], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test sol7_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys7_arr) == 1

    # linear stencils still have no seam form on a nonuniform grid
    @named advdiffp = PDESystem(
        Dt(u(t, x)) ~ -Dx(u(t, x)) + 0.05 * Dxx(u(t, x)),
        [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)],
        dom1, [t, x], [u(t, x)]
    )
    @test_throws AssertionError symbolic_discretize(
        advdiffp,
        MOLFiniteDifference(
            [x => cosgrid(20)], t; advection_scheme = WENOScheme()
        )
    )
end

@testset "WENO advection in multi-dimensional equations" begin
    # Each direction is traced once (`array_advection_rules`), so a 2D equation carries
    # two traces in one array equation.
    @parameters t x y
    @variables w(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    dom2 = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    bcs2 = [
        w(0, x, y) ~ exp(-100 * ((x - 0.4)^2 + (y - 0.4)^2)),
        w(t, 0, y) ~ 0.0, w(t, 1, y) ~ 0.0, w(t, x, 0) ~ 0.0, w(t, x, 1) ~ 0.0,
    ]
    @named pdesys = PDESystem(
        Dt(w(t, x, y)) ~ -Dx(w(t, x, y)) - Dy(w(t, x, y)),
        bcs2, dom2, [t, x, y], [w(t, x, y)]
    )
    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.05, y => 0.05], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # mixed grid: x traces the uniform kernel, y goes through the coefficient split
    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    solm_arr, sysm_arr = solve_discretized(
        pdesys, [x => 0.05, y => gridvec], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test solm_arr.retcode == SciMLBase.ReturnCode.Success
    # the interior reaches y rows 2 and 20, outside the WENO core 3:19: one frame row each
    @test narrayeqs_interior(sysm_arr) == 3

    # a trace and central differences in one 2D equation
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    @named advdiff2d = PDESystem(
        Dt(w(t, x, y)) ~ -Dx(w(t, x, y)) - Dy(w(t, x, y)) +
            0.05 * (Dxx(w(t, x, y)) + Dyy(w(t, x, y))),
        bcs2, dom2, [t, x, y], [w(t, x, y)]
    )
    sold_arr, sysd_arr = solve_discretized(
        advdiff2d, [x => 0.05, y => 0.05], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sold_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sysd_arr) == 1

end

@testset "User defined functional advection schemes" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -Dx(u(t, x))
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    # A scheme of the taps alone traces into one array expression like WENO does.
    central3(u, p, t, x, dx) = (u[3] - u[1]) / (2dx)
    scheme = FunctionalScheme{3, 1}(
        central3, [nothing], [nothing], false, []; name = "central3"
    )
    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = scheme), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # A scheme that reads the grid coordinate falls back: a trace cannot reproduce the
    # pointwise path's Float64 coordinate folds digit for digit.
    coord3(u, p, t, x, dx) = (u[3] - u[1]) / (x[3] - x[1])
    xscheme = FunctionalScheme{3, 1}(
        coord3, [nothing], [nothing], false, []; name = "coord3"
    )
    sol_arr2, sys_arr2 = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = xscheme), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr2.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr2) == 0

    # A nonuniform scheme without an `array_scheme_split` falls back; the pointwise
    # result is untouched.
    nu3(u, p, t, x, dx) = (u[3] - u[1]) / (x[3] - x[1])
    nuscheme = FunctionalScheme{3, 1}(
        nu3, [nothing], [nothing], true, []; name = "nu3"
    )
    gridvec = [0.5 * (1 - cospi(i / 40)) for i in 0:40]
    sol_arr3, sys_arr3 = solve_discretized(
        pdesys, [x => gridvec], t;
        disc_kwargs = (; advection_scheme = nuscheme), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test sol_arr3.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr3) == 0

    # A trace failure (hard branch on coordinates, which are symbols while tracing)
    # falls back, not errors.
    xbranch(u, p, t, x, dx) = x[3] > 0.5 ? (u[3] - u[2]) / dx : (u[2] - u[1]) / dx
    bscheme = FunctionalScheme{3, 1}(
        xbranch, [nothing], [nothing], false, []; name = "xbranch"
    )
    sol_arr4, sys_arr4 = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = bscheme), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr4.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr4) == 0

    # A time-dependent flux traces fine: `t` stays symbolic in the array equation.
    tflux(u, p, t, x, dx) = (1 + 0.1 * t) * (u[3] - u[1]) / (2 * dx)
    tscheme = FunctionalScheme{3, 1}(
        tflux, [nothing], [nothing], false, []; name = "tflux"
    )
    sol_arr5, sys_arr5 = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = tscheme), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr5.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr5) == 1
end

@testset "WENO advection of a nonlinear flux (Burgers)" begin
    # The scheme replaces the bare `Dx(u)`; the multiplying `u` broadcasts on. The
    # product reorders one multiplication, so parity is to one ulp rather than bitwise.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ -u(t, x) * Dx(u(t, x)) + 0.05 * Dxx(u(t, x))
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.02], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-4)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Wall-adjacent WENO products for both winds" begin
    @parameters t x
    @variables u(..)
    U = u(t, x)
    Dt, Dx = Differential.((t, x))
    viscosity, speed, amplitude, tmax = 0.0125, 0.75, 0.25, 0.3
    domains = [t ∈ Interval(0.0, tmax), x ∈ Interval(0.0, 1.0)]

    for wind in (-1, 1)
        exact(t, x) = speed - amplitude * tanh(amplitude * (wind * (x - 0.5) - speed * t) / (2 * viscosity))
        # The same traveling profile is reflected when the product changes sign.
        eq = Dt(U) ~ -wind * U * Dx(U) + viscosity * Dx(Dx(U))
        bcs = [u(0, x) ~ exact(0, x), u(t, 0) ~ exact(t, 0), u(t, 1) ~ exact(t, 1)]
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [U])
        errors = map((7, 17, 33)) do n
            disc = MOLFiniteDifference([x => 1 / (n - 1)], t; advection_scheme = WENOScheme())
            sys, span = symbolic_discretize(pdesys, disc)
            # At seven points the seven-tap core is one point, so every equation
            # is discretized pointwise. Finer grids also exercise the slice core.
            @test narrayeqs_interior(sys) == (n == 7 ? 0 : 1)
            prob = ODEProblem(mtkcompile(sys), nothing, span)
            @test length(prob.u0) == n - 2
            sol = solve(prob, Rodas4(); abstol = 1.0e-10, reltol = 1.0e-10, save_everystep = false)
            @test successful_retcode(sol)
            @test last(sol.t) == tmax
            return maximum(abs, sol[U][end, :] .- exact.(tmax, sol[Num(x)]))
        end
        @test errors[3] < errors[2] / 2
        @test errors[3] < 0.005
    end
end

@testset "WENO products with an unmatched first derivative keep their padding" begin
    @parameters t x
    @variables u(..)
    Dt, Dx = Differential.((t, x))
    U = u(t, x)
    eq = Dt(U) ~ -U * Dx(U) - x * Dx(U)
    bcs = [u(0, x) ~ x, u(t, 0) ~ 0.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [U])
    n = 11
    disc = MOLFiniteDifference([x => 1 / (n - 1)], t; advection_scheme = WENOScheme())
    sys, span = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    @test length(ODEProblem(mtkcompile(sys), nothing, span).u0) == n - 4
end

@testset "Uniform WENO coupled Burgers products preserve the array core" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt, Dx, Dy = Differential.((t, x, y))
    U, V = u(t, x, y), v(t, x, y)
    reynolds = 80.0
    eqs = [
        Dt(w) + U * Dx(w) + V * Dy(w) ~ (Dx(Dx(w)) + Dy(Dy(w))) / reynolds
            for w in (U, V)
    ]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    for wind in (-1, 1)
        profile(t, x, y) = 1 / (4 * (1 + exp(reynolds * (-t + 4 * wind * (y - x)) / 32)))
        exact_u(t, x, y) = wind * (0.75 - profile(t, x, y))
        exact_v(t, x, y) = wind * (0.75 + profile(t, x, y))
        bcs = reduce(
            vcat, map(((u, exact_u), (v, exact_v))) do (w, exact)
                [
                    w(0, x, y) ~ exact(0, x, y),
                    w(t, 0, y) ~ exact(t, 0, y), w(t, 1, y) ~ exact(t, 1, y),
                    w(t, x, 0) ~ exact(t, x, 0), w(t, x, 1) ~ exact(t, x, 1),
                ]
            end
        )
        @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [U, V])
        errors = map((10, 19)) do n
            dx = 1 / (n - 1)
            disc = MOLFiniteDifference([x => dx, y => dx], t; advection_scheme = WENOScheme())
            sys, span = symbolic_discretize(pdesys, disc)
            @test narrayeqs_interior(sys) == 2
            prob = ODEProblem(mtkcompile(sys), nothing, span)
            @test length(prob.u0) == 2 * (n - 2)^2
            sol = solve(prob, FBDF(); abstol = 1.0e-9, reltol = 1.0e-9, save_everystep = false)
            @test successful_retcode(sol)
            @test last(sol.t) == 1.0
            # The separately tracked corner values are outside these stencils.
            return maximum(((U, exact_u), (V, exact_v))) do (w, exact)
                expected = [exact(1.0, a, b) for a in sol[Num(x)][2:(end - 1)], b in sol[Num(y)][2:(end - 1)]]
                return maximum(abs, sol[w][end, 2:(end - 1), 2:(end - 1)] .- expected)
            end
        end
        @test errors[1] < 0.01
        @test errors[2] < errors[1] / 4
    end
end

@testset "Custom WENO interior keeps the functional scheme walls" begin
    @parameters t x epsilon = 1.0e-6
    @variables u(..)
    Dt, Dx = Differential.((t, x))
    U = u(t, x)
    eq = Dt(U) ~ -U * Dx(U)
    bcs = [u(0, x) ~ 1 + x^2, u(t, 0) ~ 1.0, u(t, 1) ~ 2.0]
    domains = [t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0)]
    stock = WENOScheme()
    forward(u, p, t, x, h) = (u[3] - u[2]) / h
    backward(u, p, t, x, h) = (u[end - 1] - u[end - 2]) / h
    for scheme_parameters in ([1.0e-6], Float64[])
        parameters = isempty(scheme_parameters) ? [epsilon] : Num[]
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [U], parameters)
        scheme = FunctionalScheme{5, 5}(
            stock.interior, [nothing, forward], [nothing, backward], false, scheme_parameters
        )
        disc = MOLFiniteDifference([x => 0.1], t; advection_scheme = scheme)
        sys, span = symbolic_discretize(pdesys, disc)
        prob = ODEProblem(mtkcompile(sys), nothing, span)
        i = findfirst(≈(1.01), prob.u0)
        @test i !== nothing
        @test prob.f(prob.u0, prob.p, 0.0)[i] ≈ -1.01 * (1.04 - 1.01) / 0.1
    end

    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [U])
    asymmetric = FunctionalScheme{5, 5}(
        stock.interior, [nothing, nothing, forward], [nothing, backward], false, stock.ps
    )
    disc = MOLFiniteDifference([x => 0.1], t; advection_scheme = asymmetric)
    @test_throws AssertionError symbolic_discretize(pdesys, disc)
end

@testset "Coupled time derivatives keep the original WENO discretization in either equation order" begin
    @parameters t x
    @variables u(..) v(..)
    Dt, Dx = Differential.((t, x))
    U, V = u(t, x), v(t, x)
    eqs = [Dt(U) + 2Dt(V) - V * Dx(U) ~ 0, Dt(V) + 2Dt(U) ~ 0]
    bcs = [
        u(0, x) ~ 0.0, u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(0, x) ~ 1.0, v(t, 0) ~ 1.0, v(t, 1) ~ 1.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    disc = MOLFiniteDifference([x => 1 / 16], t; advection_scheme = WENOScheme())
    for equations in (eqs, reverse(eqs))
        @named pdesys = PDESystem(equations, bcs, domains, [t, x], [U, V])
        sys, span = symbolic_discretize(pdesys, disc)
        prob = ODEProblem(mtkcompile(sys), nothing, span)
        jac = ForwardDiff.jacobian(u -> prob.f(u, prob.p, 0.0), prob.u0)
        mass = prob.f.mass_matrix
        mass_matrix = mass isa UniformScaling ? Matrix(mass, size(jac)...) : Matrix(mass)
        values = eigvals(jac, mass_matrix)
        @test maximum(real, filter(isfinite, values)) < 1.0e-10
    end
end

@testset "Centered WENO products have a generated Jacobian" begin
    @parameters t x
    @variables u(..)
    Dt, Dx = Differential.((t, x))
    U = u(t, x)
    for wind in (-1, 1), n in (7, 12)
        eq = Dt(U) ~ -wind * U * Dx(U) + 0.03 * Dx(Dx(U))
        exact(x) = 1 + x + x^2
        bcs = [u(0, x) ~ exact(x), u(t, 0) ~ exact(0), u(t, 1) ~ exact(1)]
        domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [U])
        disc = MOLFiniteDifference([x => 1 / (n - 1)], t; advection_scheme = WENOScheme())
        sys, span = symbolic_discretize(pdesys, disc)
        prob = ODEProblem(mtkcompile(sys), nothing, span; jac = true)
        expected = ForwardDiff.jacobian(u -> prob.f(u, prob.p, 0.0), prob.u0)
        actual = similar(expected)
        prob.f.jac(actual, prob.u0, prob.p, 0.0)
        @test actual ≈ expected
    end
end

@testset "Stationary systems still produce a NonlinearProblem" begin
    @parameters x
    @variables u(..)
    Dxx = Differential(x)^2

    eq = Dxx(u(x)) ~ -sinpi(x) * pi^2
    bcs = [u(0) ~ 0.0, u(1) ~ 0.0]
    domains = [x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem([eq], bcs, domains, [x], [u(x)])

    disc = MOLFiniteDifference([x => 0.05])
    prob = discretize(pdesys, disc)
    sol = solve(prob, NewtonRaphson())
    xs = sol[x]
    @test sol[u(x)] ≈ sinpi.(xs) atol = 1.0e-2
    @test all(isfinite, sol[u(x)])
end

@testset "Fallback: array-valued dependent variables" begin
    # `@variables u(..)[1:n]` discretizes to a nested getindex, whose immediate parent is
    # a component rather than a grid-shaped array. This must fall back to the pointwise
    # path rather than erroring: the array strategy may never turn a system the scalar
    # path can discretize into a failure.
    n_comp = 2
    @parameters t x p[1:n_comp] q[1:n_comp]
    @variables u(..)[1:n_comp]
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eqs = [Dt(u(t, x)[i]) ~ p[i] * Dxx(u(t, x)[i]) for i in 1:n_comp]
    bcs = reduce(
        vcat,
        [
            [
                u(0, x)[i] ~ q[i] * cos(x),
                u(t, 0)[i] ~ sin(t),
                u(t, 1)[i] ~ exp(-t) * cos(1),
            ] for i in 1:n_comp
        ]
    )
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x], [u(t, x)[i] for i in 1:n_comp], [p, q];
        initial_conditions = Dict(p => [1.5, 2.0], q => [1.2, 1.8])
    )

    disc = MOLFiniteDifference([x => 0.1], t)
    prob_arr = ode_discretize(pdesys, disc)
    sol_arr = solve(prob_arr, Rodas4(); reltol = 1.0e-10, abstol = 1.0e-10, saveat = 0.2)
    @test SciMLBase.successful_retcode(sol_arr)
    for i in 1:n_comp
        @test all(isfinite, sol_arr[u(t, x)[i]])
    end
end

# Does any subexpression of `eq` apply the operation `f`, either directly or broadcast
# over slices (`mol_broadcast(f, ...)`, which is how the array form applies it)? In the
# broadcast form the applied function is carried as a symbolic wrapper rather than the
# function itself, so it is matched by name.
function hasoperation(eq, f)
    names_f(x) = x === f || string(x) == string(f)
    function walk(x)
        x = Symbolics.unwrap(x)
        SymbolicUtils.iscall(x) || return false
        op = SymbolicUtils.operation(x)
        names_f(op) && return true
        args = SymbolicUtils.arguments(x)
        op in (broadcast, MethodOfLines.mol_broadcast) && !isempty(args) &&
            names_f(first(args)) && return true
        return any(walk, args)
    end
    return walk(eq.lhs) || walk(eq.rhs)
end

@testset "Winding form: ifelse for coefficients constant over the grid" begin
    # The pointwise path emits `ifelse(coef > 0, coef*pos, coef*neg)`. When the coefficient
    # does not vary over the grid the wind direction is a single scalar condition, so the
    # array path must emit that same `ifelse` rather than the `max`/`min` surrogate (the
    # two differ when the unselected stencil is non-finite).
    @parameters t x vel
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    bcs = [u(0, x) ~ exp(-100 * (x - 0.3)^2) + 1.0, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]

    for (name, advection, ps) in [
            ("literal", -2.0 * Dx(u(t, x)), Num[]),
            ("time dependent", -(1 + t) * Dx(u(t, x)), Num[]),
        ]
        eq = Dt(u(t, x)) ~ advection + 0.05 * Dxx(u(t, x))
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)], ps)
        sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
        @test any(eq -> hasoperation(eq, ifelse), get_eqs(sys_arr))
        @test narrayeqs_interior(sys_arr) == 1
    end

    # A coefficient that varies over the grid still needs the per-point surrogate, since
    # `ifelse` cannot broadcast over a symbolic array condition.
    eq = Dt(u(t, x)) ~ -(1 + x) * Dx(u(t, x)) + 0.05 * Dxx(u(t, x))
    @named pdesys_x = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    sol_arr, sys_arr = solve_discretized(pdesys_x, [x => 0.05], t)
    @test !any(eq -> hasoperation(eq, ifelse), get_eqs(sys_arr))
end

@testset "Interior representation is independent of grid resolution" begin
    # One interior equation whose expression size does not grow with the grid.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    # count nodes in an expression tree
    function treesize(x)
        x = Symbolics.unwrap(x)
        SymbolicUtils.iscall(x) || return 1
        return 1 + sum(treesize, SymbolicUtils.arguments(x); init = 0)
    end
    interior_size(sys) = sum(
        treesize(eq.lhs) + treesize(eq.rhs)
            for eq in get_eqs(sys) if occursin("Differential", string(eq));
        init = 0
    )

    sizes = map([21, 81]) do n
        disc = MOLFiniteDifference([x => 1 / (n - 1)], t)
        sys, _ = symbolic_discretize(pdesys, disc)
        (; n, size = interior_size(sys), narr = narrayeqs_interior(sys))
    end

    coarse, fine = sizes
    # one array equation regardless of resolution
    @test coarse.narr == 1
    @test fine.narr == 1
    # array interior expression does not grow with the grid
    @test fine.size == coarse.size
end

@testset "unsupported patterns fall back to pointwise equations" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    cases = [
        (
            Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 0.5),
            [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        ),
        (
            Dt(u(t, x)) ~ Dxx(u(t, x)) + u(1, x),
            [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        ),
        (
            Dt(u(t, x)) ~ Dxx(u(t, x)) + Dx(u(0, x)),
            [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        ),
        (
            Dt(u(t, x)) ~ Dxx(u(t, x)) + Dt(u(0, x)),
            [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        ),
        (
            Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0, 0.5),
            [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        ),
    ]
    for (eq, bcs) in cases
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => 0.1], t))
        @test narrayeqs_interior(sys) == 0
    end

    # Tangential and mixed derivatives of a face value have no scalar scheme.
    @parameters y
    Dyy = Differential(y)^2
    Dy = Differential(y)
    domains2 = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    bcs2 = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    for eq in (
            Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + Dy(u(t, 0, y)),
            Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + Dx(Dy(u(t, 0, y))),
        )
        @named pdesys2 = PDESystem(eq, bcs2, domains2, [t, x, y], [u(t, x, y)])
        sys2, _ = symbolic_discretize(pdesys2, MOLFiniteDifference([x => 0.2, y => 0.2], t))
        @test narrayeqs_interior(sys2) == 0
    end
end

@testset "Boundary conditions collapse to one equation per face" begin
    # Boundaries on a face are sliceable for the same reason the interior is: the index
    # along the boundary's own direction is fixed across the face, so every point there
    # selects the same stencil. Without this the boundary stays pointwise and dominates
    # the equation count in 2D/3D, where it scales with the surface.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    counts = map([8, 16]) do n
        disc = MOLFiniteDifference(
            [x => 1 / (n - 1), y => 1 / (n - 1)], t
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        length(get_eqs(sys))
    end
    # total equation count is independent of resolution in 2D
    @test counts[1] == counts[2]
    # one interior equation plus one per face
    @test counts[1] <= 12

    disc = MOLFiniteDifference([x => 0.1, y => 0.1], t)
    sol = solve(
        ode_discretize(pdesys, disc), Rodas4();
        reltol = 1.0e-10, abstol = 1.0e-10, saveat = 0.025
    )
    @test successful_retcode(sol)
end

@testset "Boundary value in interior equation (1D both edges)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 0) - u(t, 1)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
    # dx = 0.05 → 21 points: u(t, 0) → [1], u(t, 1) → [21]
    int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    int_str = string(int_eq)
    @test occursin("[1]", int_str)
    @test occursin("[21]", int_str)

    treesize(x) = let u = Symbolics.unwrap(x)
        SymbolicUtils.iscall(u) ? 1 + sum(treesize, SymbolicUtils.arguments(u); init = 0) : 1
    end
    counts = map([11, 41]) do n
        disc = MOLFiniteDifference(
            [x => 1 / (n - 1)], t
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        int = only(filter(isinterioreq, get_eqs(sys)))
        (narrayeqs_interior(sys), treesize(int.lhs) + treesize(int.rhs))
    end
    @test counts[1][1] == counts[2][1] == 1
    @test counts[1][2] == counts[2][2]
end

@testset "Boundary value with nonzero Dirichlet actually drives the interior" begin
    # Nonzero BC: bitwise RHS proves substitution. Trajectory checks use rtol like the rest
    # of this file; array vs scalar codegen is not bit-identical across Rosenbrock stages.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 1)
    bcs = [u(0, x) ~ 0.0, u(t, 0) ~ 0.0, u(t, 1) ~ exp(-t)]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t)
    sys_arr, _ = symbolic_discretize(pdesys, disc)
    prob_arr = ode_discretize(pdesys, disc)

    @test narrayeqs_interior(sys_arr) == 1
    int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    @test occursin("[21]", string(int_eq))

    du_arr = similar(prob_arr.u0)
    prob_arr.f(du_arr, prob_arr.u0, prob_arr.p, 0.0)
    @test maximum(abs.(du_arr)) > 1

    sol_arr, _ = solve_discretized(pdesys, dxs, t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test maximum(abs.(sol_arr[u(t, x)])) > 0.05

    @parameters y
    Dyy = Differential(y)^2
    eq2 = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, y)
    bcs2 = [
        u(0, x, y) ~ 0.0,
        u(t, 0, y) ~ sinpi(y), u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains2 = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys2 = PDESystem(eq2, bcs2, domains2, [t, x, y], [u(t, x, y)])
    dxs2 = [x => 0.1, y => 0.1]
    disc2 = MOLFiniteDifference(dxs2, t)
    sys2, _ = symbolic_discretize(pdesys2, disc2)
    prob2_arr = ode_discretize(pdesys2, disc2)

    @test narrayeqs_interior(sys2) == 1
    face_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys2)))
    @test occursin("1:1", string(face_eq))

    du2_arr = similar(prob2_arr.u0)
    prob2_arr.f(du2_arr, prob2_arr.u0, prob2_arr.p, 0.0)
    @test maximum(abs.(du2_arr)) > 1

    sol2_arr, _ = solve_discretized(pdesys2, dxs2, t)
    @test SciMLBase.successful_retcode(sol2_arr)
    @test maximum(abs.(sol2_arr[u(t, x, y)])) > 0.05
end

@testset "Boundary value in interior equation (2D face slice and corner)" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]

    @named face_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, y),
        bcs, domains, [t, x, y], [u(t, x, y)]
    )
    sol_arr, sys_arr = solve_discretized(face_sys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
    face_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    @test occursin("1:1", string(face_eq))

    # Free-standing corner: scalar boundaryvalfuncs leave u(t,0,0) symbolic; array does not.
    # No scalar parity — prove the array path is runnable and drives the interior.
    corner_bcs = [
        u(0, x, y) ~ 0.0,
        u(t, 0, y) ~ 1.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 1.0, u(t, x, 1) ~ 0.0,
    ]
    @named corner_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, 0),
        corner_bcs, domains, [t, x, y], [u(t, x, y)]
    )
    dxs_c = [x => 0.1, y => 0.1]
    disc = MOLFiniteDifference(
        dxs_c, t
    )
    sys_corner, _ = symbolic_discretize(corner_sys, disc)
    @test narrayeqs_interior(sys_corner) == 1
    corner_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_corner)))
    corner_str = string(corner_eq)
    @test occursin("[1, 1]", corner_str) || occursin("[1,1]", corner_str)
    @test !occursin("u(t, 0, 0)", corner_str) && !occursin("u(t,0,0)", corner_str)
    for eq in get_eqs(sys_corner)
        s = string(eq)
        @test !occursin("u(t, 0, 0)", s) && !occursin("u(t,0,0)", s)
    end

    prob_c = ode_discretize(corner_sys, disc)
    du_c = similar(prob_c.u0)
    prob_c.f(du_c, prob_c.u0, prob_c.p, 0.0)
    @test maximum(abs.(du_c)) > 1
    sol_c = solve(prob_c, Rodas4())
    @test SciMLBase.successful_retcode(sol_c)
    @test maximum(abs.(sol_c[u(t, x, y)])) > 0.05
end

@testset "Boundary value of a coupled variable in the interior" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eqs = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t, 1),
        Dt(v(t, x)) ~ Dxx(v(t, x)) - u(t, x),
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0, x) ~ 0.0,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
end

@testset "Boundary value in interior on a nonuniform grid" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 1)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    sol_arr, sys_arr = solve_discretized(pdesys, [x => gridvec], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Boundary value as upwind coefficient stays in array form" begin
    # Pointwise path also leaves u(t,1) symbolic inside winding coefficients, so no parity.
    # Array must substitute via winding coefctx and remain runnable.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -u(t, 1) * Dx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ exp(-t)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(
        dxs, t
    )
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    wind_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
    wind_str = string(wind_eq)
    @test occursin("[21]", wind_str)
    for e in get_eqs(sys)
        s = string(e)
        @test !occursin("u(t, 1)", s) && !occursin("u(t,1)", s)
    end

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Boundary value in a periodic direction stays in array form" begin
    # Scalar boundaryvalfuncs skip interface faces, so no scalar parity here.
    # Prove every wrap/core equation substitutes u(t,0) and the ODE is runnable.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 0)
    bcs = [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(
        dxs, t
    )
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    per_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
    @test occursin("[1]", string(per_eq))
    for e in get_eqs(sys)
        s = string(e)
        @test !occursin("u(t, 0)", s) && !occursin("u(t,0)", s)
    end

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Face boundary value in a doubly periodic domain" begin
    # u(t,0,y) keeps a free argument, so on the four all-singleton wrap boxes the
    # pointwise equation carries it as u(t, 0, <grid value>) after valmaps; the element
    # rules must key on that form. Prove nothing stays symbolic and the ODE is runnable.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, y)
    bcs = [
        u(0, x, y) ~ sinpi(2x) * sinpi(2y),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ u(t, x, 1),
    ]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
    dxs = [x => 0.2, y => 0.2]

    disc = MOLFiniteDifference(dxs, t)
    sys, _ = symbolic_discretize(pdesys, disc)
    # 3 bands per periodic direction: 5 multi-point boxes in array form, 4
    # all-singleton wrap boxes as scalar equations.
    @test narrayeqs_interior(sys) == 5
    for e in get_eqs(sys)
        s = string(e)
        @test !occursin("u(t, 0,", s) && !occursin("u(t,0,", s)
    end
    # Each wrap-point equation references the substituted seam element u[1:1, j:j].
    wrap_eqs = filter(e -> isinterioreq(e) && !isarrayeq(e), get_eqs(sys))
    @test length(wrap_eqs) == 4
    @test all(e -> occursin("[1:1, ", string(e)), wrap_eqs)

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Edge-aligned interpolant matches half_offset_centered_difference" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 1)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => 0.05], t; grid_align = edge_align)
    vmap = MethodOfLines.VariableMap(pdesys, disc)
    s = MethodOfLines.construct_discrete_space(vmap, disc)
    orders = Dict(map(xx -> xx => [1, 2], vmap.x̄))
    derivweights = MethodOfLines.construct_differential_discretizer(
        pdesys, s, disc, orders
    )
    ud = MethodOfLines.depvar(MethodOfLines.safe_unwrap(u(t, x)), s)
    args = MethodOfLines.ivs(ud, s)
    indexmap = Dict(args[i] => i for i in 1:length(args))
    n = length(s, args[1])
    ranges = Dict(1 => 2:(n - 1))
    ufunc(v, I, _) = s.discvars[v][I]
    for (u_, IIj) in ((u(t, 1), n - 1), (u(t, 0), 1))
        u_uw = MethodOfLines.safe_unwrap(u_)
        got = MethodOfLines.array_edge_aligned_boundary_value(
            u_uw, s, ranges, indexmap, derivweights
        )
        want = MethodOfLines.half_offset_centered_difference(
            derivweights.interpmap[args[1]], CartesianIndex(IIj),
            s, [], (1, args[1]), ud, ufunc
        )
        @test isequal(got, want)
    end

    # Singleton-y wrap/frame: scalar_out && pin_dims == 1 with N = 2, so the
    # interpolant is still half_offset_centered_difference at CartesianIndex(1, k).
    @parameters y
    Dyy = Differential(y)^2
    eq2 = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, y)
    bcs2 = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains2 = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys2 = PDESystem(eq2, bcs2, domains2, [t, x, y], [u(t, x, y)])
    disc2 = MOLFiniteDifference([x => 0.1, y => 0.1], t; grid_align = edge_align)
    vmap2 = MethodOfLines.VariableMap(pdesys2, disc2)
    s2 = MethodOfLines.construct_discrete_space(vmap2, disc2)
    orders2 = Dict(map(xx -> xx => [1, 2], vmap2.x̄))
    derivweights2 = MethodOfLines.construct_differential_discretizer(
        pdesys2, s2, disc2, orders2
    )
    ud2 = MethodOfLines.depvar(MethodOfLines.safe_unwrap(u(t, x, y)), s2)
    args2 = MethodOfLines.ivs(ud2, s2)
    indexmap2 = Dict(args2[i] => i for i in 1:length(args2))
    nx = length(s2, args2[1])
    k = cld(length(s2, args2[2]), 2)
    ranges2 = Dict(1 => 2:(nx - 1), 2 => k:k)
    ufunc2(v, I, _) = s2.discvars[v][I]
    u_uw2 = MethodOfLines.safe_unwrap(u(t, 0, y))
    got2 = MethodOfLines.array_edge_aligned_boundary_value(
        u_uw2, s2, ranges2, indexmap2, derivweights2
    )
    want2 = MethodOfLines.half_offset_centered_difference(
        derivweights2.interpmap[args2[1]], CartesianIndex(1, k),
        s2, [], (1, args2[1]), ud2, ufunc2
    )
    @test isequal(got2, want2)

    # Fully pinned corner is the tensor product of the two axis interpolants.
    u_c = MethodOfLines.safe_unwrap(u(t, 0, 0))
    got_c = MethodOfLines.array_edge_aligned_boundary_value(
        u_c, s2, ranges2, indexmap2, derivweights2
    )
    ws_x, taps_x = MethodOfLines.array_interp_weights_and_taps(
        ud2, args2[1], 1, s2, derivweights2
    )
    ws_y, taps_y = MethodOfLines.array_interp_weights_and_taps(
        ud2, args2[2], 1, s2, derivweights2
    )
    arr2 = MethodOfLines.array_variable(ud2, s2)
    tw = []
    ts = []
    for combo in Iterators.product(eachindex(taps_x), eachindex(taps_y))
        push!(tw, ws_x[combo[1]] * ws_y[combo[2]])
        push!(ts, arr2[taps_x[combo[1]], taps_y[combo[2]]])
    end
    @test isequal(got_c, MethodOfLines.sym_dot(tw, ts))
end

@testset "Boundary value in interior on an edge-aligned grid (1D both edges)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 0) - u(t, 1)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.05], t; disc_kwargs = (; grid_align = edge_align)
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 1
    @test !leftover_bval(sys_arr, ("u(t, 0)", "u(t,0)", "u(t, 1)", "u(t,1)"))

    counts = map([10, 40]) do n
        disc = MOLFiniteDifference([x => n], t; grid_align = edge_align)
        sys, _ = symbolic_discretize(pdesys, disc)
        (narrayeqs_interior(sys), interior_treesize(sys))
    end
    @test counts[1][1] == counts[2][1] == 1
    @test counts[1][2] == counts[2][2]
end

@testset "Edge-aligned nonzero Dirichlet drives the interior" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 1)
    bcs = [u(0, x) ~ 0.0, u(t, 0) ~ 0.0, u(t, 1) ~ exp(-t)]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t; grid_align = edge_align)
    sys_arr, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys_arr) == 1
    @test !leftover_bval(sys_arr, ("u(t, 1)", "u(t,1)"))

    prob_arr = ode_discretize(pdesys, disc)
    du_arr = similar(prob_arr.u0)
    prob_arr.f(du_arr, prob_arr.u0, prob_arr.p, 0.0)
    @test maximum(abs.(du_arr)) > 1

    sol_arr, _ = solve_discretized(
        pdesys, dxs, t; disc_kwargs = (; grid_align = edge_align)
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test maximum(abs.(sol_arr[u(t, x)])) > 0.05
end

@testset "Edge-aligned interpolation order is not hardcoded" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 1)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    # interpmap uses max(4, approx_order): 2 and 4 stay leftover-free with the
    # same interpolant; 6 widens the stencil.
    eqstrs = Dict{Int, String}()
    for order in (2, 4, 6)
        disc = MOLFiniteDifference(
            [x => 0.05], t; approx_order = order, grid_align = edge_align
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        @test narrayeqs_interior(sys) == 1
        @test !leftover_bval(sys, ("u(t, 1)", "u(t,1)"))
        int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
        eqstrs[order] = string(int_eq)
    end
    @test eqstrs[6] != eqstrs[4]
end

@testset "Edge-aligned boundary value of a coupled variable" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eqs = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t, 1),
        Dt(v(t, x)) ~ Dxx(v(t, x)) - u(t, x),
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0, x) ~ 0.0,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)])
    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.05], t; disc_kwargs = (; grid_align = edge_align)
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 2
    @test !leftover_bval(sys_arr, ("v(t, 1)", "v(t,1)"))
end

@testset "Edge-aligned boundary value on a nonuniform grid" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 1)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => gridvec], t; disc_kwargs = (; grid_align = edge_align)
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 1
    @test !leftover_bval(sys_arr, ("u(t, 1)", "u(t,1)"))
end

@testset "Edge-aligned boundary value as upwind coefficient" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    eq = Dt(u(t, x)) ~ -u(t, 1) * Dx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ exp(-t)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => 0.05], t; grid_align = edge_align)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    @test !leftover_bval(sys, ("u(t, 1)", "u(t,1)"))
    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Edge-aligned boundary value in a periodic direction" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 0)
    bcs = [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
    disc = MOLFiniteDifference([x => 0.05], t; grid_align = edge_align)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    @test !leftover_bval(sys, ("u(t, 0)", "u(t,0)"))
    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Edge-aligned face boundary value (2D)" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    bcs = [
        u(0, x, y) ~ 0.0,
        u(t, 0, y) ~ sinpi(y), u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    @named face_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, y),
        bcs, domains, [t, x, y], [u(t, x, y)]
    )
    sizes = map([8, 16]) do n
        disc = MOLFiniteDifference(
            [x => n, y => n], t; grid_align = edge_align
        )
        sys, _ = symbolic_discretize(face_sys, disc)
        (narrayeqs_interior(sys), interior_treesize(sys), leftover_bval(sys, ("u(t, 0,", "u(t,0,")))
    end
    @test sizes[1][1] == sizes[2][1] == 1
    @test sizes[1][2] == sizes[2][2]
    @test !sizes[1][3] && !sizes[2][3]

    dxs = [x => 0.1, y => 0.1]
    disc = MOLFiniteDifference(dxs, t; grid_align = edge_align)
    sys_arr, _ = symbolic_discretize(face_sys, disc)
    @test narrayeqs_interior(sys_arr) == 1
    @test !leftover_bval(sys_arr, ("u(t, 0,", "u(t,0,"))
    face_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    @test occursin("1:1", string(face_eq))

    prob_arr = ode_discretize(face_sys, disc)
    du_arr = similar(prob_arr.u0)
    prob_arr.f(du_arr, prob_arr.u0, prob_arr.p, 0.0)
    @test maximum(abs.(du_arr)) > 1

    sol_arr, _ = solve_discretized(
        face_sys, dxs, t; disc_kwargs = (; grid_align = edge_align)
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test maximum(abs.(sol_arr[u(t, x, y)])) > 0.05
end

@testset "Edge-aligned face boundary value in a doubly periodic domain" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, y)
    bcs = [
        u(0, x, y) ~ sinpi(2x) * sinpi(2y),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ u(t, x, 1),
    ]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
    dxs = [x => 0.2, y => 0.2]

    disc = MOLFiniteDifference(dxs, t; grid_align = edge_align)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) >= 1
    @test !leftover_bval(sys, ("u(t, 0,", "u(t,0,"))
    wrap_eqs = filter(e -> isinterioreq(e) && !isarrayeq(e), get_eqs(sys))
    @test all(
        e -> !occursin("u(t, 0,", string(e)) && !occursin("u(t,0,", string(e)),
        wrap_eqs
    )

    counts = map([0.2, 0.1]) do dx
        d = MOLFiniteDifference([x => dx, y => dx], t; grid_align = edge_align)
        sy, _ = symbolic_discretize(pdesys, d)
        narrayeqs_interior(sy)
    end
    @test counts[1] == counts[2]
    @test counts[1] >= 1

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Edge-aligned corner boundary value" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    corner_bcs = [
        u(0, x, y) ~ 0.0,
        u(t, 0, y) ~ 1.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 1.0, u(t, x, 1) ~ 0.0,
    ]
    @named corner_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(t, 0, 0),
        corner_bcs, domains, [t, x, y], [u(t, x, y)]
    )
    disc = MOLFiniteDifference(
        [x => 0.1, y => 0.1], t; grid_align = edge_align
    )
    sys_corner, _ = symbolic_discretize(corner_sys, disc)
    @test narrayeqs_interior(sys_corner) == 1
    @test !leftover_bval(sys_corner, ("u(t, 0, 0)", "u(t,0,0)"))
    prob_c = ode_discretize(corner_sys, disc)
    du_c = similar(prob_c.u0)
    prob_c.f(du_c, prob_c.u0, prob_c.p, 0.0)
    @test maximum(abs.(du_c)) > 1
    sol_c = solve(prob_c, Rodas4())
    @test SciMLBase.successful_retcode(sol_c)
end

@testset "Edge-aligned and staggered boundary-value fallbacks" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    cases = [
        (
            Dt(u(t, x)) ~ Dxx(u(t, x)) + Dx(u(t, 1)),
            [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        ),
        (
            Dt(u(t, x)) ~ Dxx(u(t, x)) + u(t, 0.5),
            [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        ),
    ]
    for (eq, bcs) in cases
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
        sys, _ = symbolic_discretize(
            pdesys, MOLFiniteDifference([x => 0.1], t; grid_align = edge_align)
        )
        @test narrayeqs_interior(sys) == 0
    end

    @parameters t x
    @variables ρ(..) ϕ(..)
    Dt = Differential(t)
    Dx = Differential(x)
    L = 2.0
    eq = [
        Dt(ρ(t, x)) + Dx(ϕ(t, x)) + ρ(t, L) ~ 0,
        Dt(ϕ(t, x)) + 25.0 * Dx(ρ(t, x)) ~ 0,
    ]
    bcs = [
        ρ(0, x) ~ exp(-x^2), ϕ(0.0, x) ~ 0.0,
        Dx(ρ(t, L)) ~ 0.0, ϕ(t, -L) ~ 0.0,
    ]
    domains_s = [t ∈ Interval(0.0, 0.1), x ∈ Interval(-L, L)]
    @named stag = PDESystem(eq, bcs, domains_s, [t, x], [ρ(t, x), ϕ(t, x)])
    disc = MOLFiniteDifference(
        [x => 0.125], t; grid_align = MethodOfLines.StaggeredGrid(),
        edge_aligned_var = ϕ(t, x)
    )
    sys, _ = symbolic_discretize(stag, disc)
    # ρ carries the interior boundary value and falls back; ϕ stays in array form
    @test narrayeqs_interior(sys) == 1
end

# Staggered grids: each variable's alignment fixes its interior stencil taps, so the
# interior collapses to one array equation per PDE. Staggered problems build
# SplitODEProblems without symbolic indexing, so solutions are compared positionally.

@testset "Derivative of a boundary value in the interior (1D both edges)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    treesize(x) = let u = Symbolics.unwrap(x)
        SymbolicUtils.iscall(u) ?
            1 + sum(treesize, SymbolicUtils.arguments(u); init = 0) : 1
    end

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + Dx(u(t, 0)) - Dx(u(t, 1))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
    int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    int_str = string(int_eq)
    # dx = 0.05 → 21 points: one-sided stencils at [1] and [21] reach inward.
    @test occursin("[1]", int_str)
    @test occursin("[21]", int_str)
    for e in get_eqs(sys_arr)
        s = string(e)
        @test !occursin("u(t, 0)", s) && !occursin("u(t,0)", s)
        @test !occursin("u(t, 1)", s) && !occursin("u(t,1)", s)
    end

    counts = map([11, 41]) do n
        disc = MOLFiniteDifference([x => 1 / (n - 1)], t)
        sys, _ = symbolic_discretize(pdesys, disc)
        int = only(filter(isinterioreq, get_eqs(sys)))
        (narrayeqs_interior(sys), treesize(int.lhs) + treesize(int.rhs))
    end
    @test counts[1][1] == counts[2][1] == 1
    @test counts[1][2] == counts[2][2]
end

@testset "Derivative of a boundary value drives the interior" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + Dx(u(t, 1))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t)
    sys_arr, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys_arr) == 1
    int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    @test occursin("[21]", string(int_eq))

    @named pdesys_plain = PDESystem(
        Dt(u(t, x)) ~ Dxx(u(t, x)), bcs, domains, [t, x], [u(t, x)]
    )
    prob_arr = ode_discretize(pdesys, disc)
    prob_plain = ode_discretize(pdesys_plain, disc)
    @test prob_arr.u0 == prob_plain.u0
    du_arr = similar(prob_arr.u0)
    du_plain = similar(prob_plain.u0)
    prob_arr.f(du_arr, prob_arr.u0, prob_arr.p, 0.0)
    prob_plain.f(du_plain, prob_arr.u0, prob_plain.p, 0.0)
    @test all(isfinite, du_arr)
    @test maximum(abs.(du_arr)) > 0
    delta = du_arr .- du_plain
    @test du_arr != du_plain
    @test all(!iszero, delta)
    # Independently compiled `f`s reassociate the Laplacian, so the wall-derivative
    # offset is constant to working precision rather than bitwise.
    @test maximum(abs.(delta .- first(delta))) < 1.0e-12

    sol_arr, _ = solve_discretized(pdesys, dxs, t)
    @test SciMLBase.successful_retcode(sol_arr)
end

@testset "Higher-order and higher-approx-order boundary-value derivatives" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + Dxx(u(t, 1))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    for order in (2, 4, 6)
        disc = MOLFiniteDifference([x => 0.05], t; approx_order = order)
        sys, _ = symbolic_discretize(pdesys, disc)
        @test narrayeqs_interior(sys) == 1
        for e in get_eqs(sys)
            s = string(e)
            @test !occursin("u(t, 1)", s) && !occursin("u(t,1)", s)
        end
    end

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Boundary-value derivative on a nonuniform grid" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + Dx(u(t, 1))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    sol_arr, sys_arr = solve_discretized(pdesys, [x => gridvec], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
    for e in get_eqs(sys_arr)
        s = string(e)
        @test !occursin("u(t, 1)", s) && !occursin("u(t,1)", s)
    end
end

@testset "Boundary-value derivative as upwind coefficient stays in array form" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -Dx(u(t, 1)) * Dx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ exp(-t)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    wind_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
    @test occursin("[21]", string(wind_eq))
    for e in get_eqs(sys)
        s = string(e)
        @test !occursin("u(t, 1)", s) && !occursin("u(t,1)", s)
    end

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Boundary-value derivative of a coupled variable" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eqs = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + Dx(v(t, 1)),
        Dt(v(t, x)) ~ Dxx(v(t, x)) - u(t, x),
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0, x) ~ 0.0,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
    for e in get_eqs(sys_arr)
        s = string(e)
        @test !occursin("v(t, 1)", s) && !occursin("v(t,1)", s)
    end
end

@testset "Face and corner boundary-value derivatives in 2D" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]

    @named face_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + Dx(u(t, 0, y)),
        bcs, domains, [t, x, y], [u(t, x, y)]
    )
    sol_arr, sys_arr = solve_discretized(face_sys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
    face_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    @test occursin("1:1", string(face_eq))
    for e in get_eqs(sys_arr)
        s = string(e)
        @test !occursin("u(t, 0,", s) && !occursin("u(t,0,", s)
    end

    corner_bcs = [
        u(0, x, y) ~ 0.0,
        u(t, 0, y) ~ 1.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 1.0, u(t, x, 1) ~ 0.0,
    ]
    @named corner_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + Dx(u(t, 0, 0)),
        corner_bcs, domains, [t, x, y], [u(t, x, y)]
    )
    dxs_c = [x => 0.1, y => 0.1]
    disc = MOLFiniteDifference(dxs_c, t)
    sys_corner, _ = symbolic_discretize(corner_sys, disc)
    @test narrayeqs_interior(sys_corner) == 1
    corner_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_corner)))
    corner_str = string(corner_eq)
    @test occursin("[1, 1]", corner_str) || occursin("[1,1]", corner_str)
    for e in get_eqs(sys_corner)
        s = string(e)
        @test !occursin("u(t, 0, 0)", s) && !occursin("u(t,0,0)", s)
    end

    prob_c = ode_discretize(corner_sys, disc)
    du_c = similar(prob_c.u0)
    prob_c.f(du_c, prob_c.u0, prob_c.p, 0.0)
    @test all(isfinite, du_c)
    @test maximum(abs.(du_c)) > 0
    sol_c = solve(prob_c, Rodas4())
    @test SciMLBase.successful_retcode(sol_c)
end

@testset "Boundary-value derivative in a periodic direction stays in array form" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + Dx(u(t, 0))
    bcs = [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    per_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
    # Periodic seam derivative wraps to the two neighbors (n = 21 → [2], [20]).
    per_str = string(per_eq)
    @test occursin("(u(t))[2]", per_str) && occursin("(u(t))[20]", per_str)
    wrap_eqs = filter(e -> isinterioreq(e) && !isarrayeq(e), get_eqs(sys))
    @test !isempty(wrap_eqs)
    @test all(
        e -> occursin("(u(t))[2:2]", string(e)) && occursin("(u(t))[20:20]", string(e)),
        wrap_eqs
    )
    for e in get_eqs(sys)
        s = string(e)
        @test !occursin("u(t, 0)", s) && !occursin("u(t,0)", s)
    end

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Face boundary-value derivative in a doubly periodic domain" begin
    # Same 5-box / 4-wrap split as the face-value case.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + Dx(u(t, 0, y))
    bcs = [
        u(0, x, y) ~ sinpi(2x) * sinpi(2y),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ u(t, x, 1),
    ]
    domains = [t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
    disc = MOLFiniteDifference([x => 0.2, y => 0.2], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 5
    for e in get_eqs(sys)
        s = string(e)
        @test !occursin("u(t, 0,", s) && !occursin("u(t,0,", s)
    end
    wrap_eqs = filter(e -> isinterioreq(e) && !isarrayeq(e), get_eqs(sys))
    @test length(wrap_eqs) == 4
    # Periodic seam derivative wraps to the two neighbors (n = 6 → [2:2, …], [5:5, …]).
    @test all(
        e -> occursin("(u(t))[2:2,", string(e)) && occursin("(u(t))[5:5,", string(e)),
        wrap_eqs
    )
    array_eqs = filter(e -> isinterioreq(e) && isarrayeq(e), get_eqs(sys))
    @test all(
        e -> occursin("[2:2", string(e)) && occursin("[5:5", string(e)),
        array_eqs
    )

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

function has_time_literal_leftover(eq)
    return occursin(r"[A-Za-z_][\w]*\((?:0|0\.0),", string(eq))
end

const _IC_FIELD_OPS = (
    MethodOfLines.array_const_field_1,
    MethodOfLines.array_const_field_2,
    MethodOfLines.array_const_field_3,
)

function ic_field_floats(A)
    A = SymbolicUtils.unwrap_const(Symbolics.unwrap(A))
    A isa AbstractArray || throw(ArgumentError("held IC field is not an array"))
    return vec(
        Float64[float(SymbolicUtils.unwrap_const(Symbolics.unwrap(x))) for x in A]
    )
end

function held_ic_field(eq)
    function walk(x)
        x = Symbolics.unwrap(x)
        SymbolicUtils.iscall(x) || return nothing
        op = SymbolicUtils.operation(x)
        if any(f -> op === f, _IC_FIELD_OPS)
            return ic_field_floats(only(SymbolicUtils.arguments(x)))
        end
        for a in SymbolicUtils.arguments(x)
            v = walk(a)
            v === nothing || return v
        end
        return nothing
    end
    return something(walk(eq.lhs), walk(eq.rhs))
end

interior_x(dx) = collect(dx:dx:(1 - dx))

@testset "Time-literal in interior equation (1D)" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0, x)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    disc = MOLFiniteDifference([x => 0.05], t)
    sys_arr, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys_arr) == 1
    int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    @test occursin("array_const_field", string(int_eq))
    @test held_ic_field(int_eq) == sinpi.(interior_x(0.05))
    @test !any(has_time_literal_leftover, get_eqs(sys_arr))

    prob_dae = discretize(pdesys, disc)
    @test prob_dae isa SciMLBase.DAEProblem
    resid = similar(prob_dae.u0)
    du0 = zero(prob_dae.u0)
    prob_dae.f(resid, du0, prob_dae.u0, prob_dae.p, 0.0)
    @test all(isfinite, resid)

    sol_arr, _ = solve_discretized(pdesys, [x => 0.05], t)
    @test SciMLBase.successful_retcode(sol_arr)

    treesize(x) = let u = Symbolics.unwrap(x)
        SymbolicUtils.iscall(u) ? 1 + sum(treesize, SymbolicUtils.arguments(u); init = 0) : 1
    end
    counts = map([11, 41]) do n
        disc = MOLFiniteDifference([x => 1 / (n - 1)], t)
        sys, _ = symbolic_discretize(pdesys, disc)
        int = only(filter(isinterioreq, get_eqs(sys)))
        (narrayeqs_interior(sys), treesize(int.lhs) + treesize(int.rhs))
    end
    @test counts[1][1] == counts[2][1] == 1
    @test counts[1][2] == counts[2][2]

    # `u(0.0, x)` is the same IC time as `u(0, x)` (`isequal(0, 0.0)`).
    eq00 = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0.0, x)
    @named pdesys00 = PDESystem(eq00, bcs, domains, [t, x], [u(t, x)])
    sys00, _ = symbolic_discretize(pdesys00, MOLFiniteDifference([x => 0.1], t))
    @test narrayeqs_interior(sys00) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys00))

    # Frame points at approximation order 4 must substitute leftovers too.
    sys4, _ = symbolic_discretize(
        pdesys, MOLFiniteDifference([x => 0.05], t; approx_order = 4)
    )
    @test narrayeqs_interior(sys4) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys4))

    # Nonzero initial time: `u(1, x)` on `[1, 1.1]`.
    domains1 = [t ∈ Interval(1.0, 1.1), x ∈ Interval(0.0, 1.0)]
    eq1 = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(1, x)
    bcs1 = [u(1, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    @named pdesys1 = PDESystem(eq1, bcs1, domains1, [t, x], [u(t, x)])
    sys1, _ = symbolic_discretize(pdesys1, MOLFiniteDifference([x => 0.1], t))
    @test narrayeqs_interior(sys1) == 1
    @test !any(eq -> occursin(r"[A-Za-z_][\w]*\((?:1|1\.0),", string(eq)), get_eqs(sys1))

    # Pure time-literals are valid on an edge-aligned grid.
    sys_e, _ = symbolic_discretize(
        pdesys, MOLFiniteDifference([x => 0.05], t; grid_align = edge_align)
    )
    @test narrayeqs_interior(sys_e) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys_e))

    # Time last: `u(x, 0)` is a time-literal, not `u(t, 0)`.
    eq_tl = Dt(u(x, t)) ~ Dxx(u(x, t)) + u(x, 0)
    bcs_tl = [u(x, 0) ~ sinpi(x), u(0, t) ~ 0.0, u(1, t) ~ 0.0]
    @named pdesys_tl = PDESystem(eq_tl, bcs_tl, domains, [x, t], [u(x, t)])
    sys_tl, _ = symbolic_discretize(pdesys_tl, MOLFiniteDifference([x => 0.05], t))
    @test narrayeqs_interior(sys_tl) == 1
    int_tl = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_tl)))
    @test held_ic_field(int_tl) == sinpi.(interior_x(0.05))
    @test !any(eq -> occursin(r"\bu\([^)]*,\s*(?:0|0\.0)\)", string(eq)), get_eqs(sys_tl))
end

@testset "Time-literal with nonzero IC actually drives the residual" begin
    # Constant IC: Dxx(1) = 0, so du comes only from +u(0, x). A dropped
    # time-literal would give du ≈ 0.
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0, x)
    bcs = [u(0, x) ~ 1.0, u(t, 0) ~ 1.0, u(t, 1) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t)
    sys_arr, _ = symbolic_discretize(pdesys, disc)
    prob_arr = ode_discretize(pdesys, disc)

    @test narrayeqs_interior(sys_arr) == 1
    int_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr)))
    @test all(==(1.0), held_ic_field(int_eq))

    du_arr = similar(prob_arr.u0)
    prob_arr.f(du_arr, prob_arr.u0, prob_arr.p, 0.0)
    @test all(x -> isapprox(x, 1; atol = 1.0e-10), du_arr)

    sol_arr, _ = solve_discretized(pdesys, dxs, t)
    @test SciMLBase.successful_retcode(sol_arr)
end

@testset "Time-literal in interior equation (2D and mixed edges)" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]

    @named vol_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(0, x, y),
        bcs, domains, [t, x, y], [u(t, x, y)]
    )
    sol_arr, sys_arr = solve_discretized(vol_sys, [x => 0.1, y => 0.1], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys_arr))

    @named face_sys = PDESystem(
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + u(0, 0, y),
        bcs, domains, [t, x, y], [u(t, x, y)]
    )
    sol_f, sys_f = solve_discretized(face_sys, [x => 0.1, y => 0.1], t)
    @test SciMLBase.successful_retcode(sol_f)
    @test narrayeqs_interior(sys_f) == 1
    face_eq = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_f)))
    @test occursin("array_const_field", string(face_eq))
    @test !any(has_time_literal_leftover, get_eqs(sys_f))

    eq1d = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0, 1)
    bcs1d = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains1d = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named mix_sys = PDESystem(eq1d, bcs1d, domains1d, [t, x], [u(t, x)])
    sys_mix, _ = symbolic_discretize(mix_sys, MOLFiniteDifference([x => 0.05], t))
    @test narrayeqs_interior(sys_mix) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys_mix))
end

@testset "Time-literal of a coupled variable in the interior" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eqs = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + v(0, x),
        Dt(v(t, x)) ~ Dxx(v(t, x)) - u(t, x),
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0, x) ~ sinpi(x),
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 2
    @test !any(has_time_literal_leftover, get_eqs(sys_arr))

    # Nested IC `u(0, x) ~ v(0, x)` resolves to `v`'s formula.
    eqs_n = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0, x),
        Dt(v(t, x)) ~ Dxx(v(t, x)),
    ]
    bcs_n = [
        u(0, x) ~ v(0, x), v(0, x) ~ sinpi(x),
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    @named nested = PDESystem(eqs_n, bcs_n, domains, [t, x], [u(t, x), v(t, x)])
    sys_n, _ = symbolic_discretize(nested, MOLFiniteDifference([x => 0.1], t))
    @test narrayeqs_interior(sys_n) == 2
    @test !any(has_time_literal_leftover, get_eqs(sys_n))
    u_n = only(
        filter(get_eqs(sys_n)) do eq
            isinterioreq(eq) && isarrayeq(eq) && occursin("array_const_field", string(eq))
        end
    )
    @test held_ic_field(u_n) == sinpi.(interior_x(0.1))

    # `u(0, x) ~ v(0, 1)` binds x => 1, it does not copy v's whole field.
    bcs_pt = [
        u(0, x) ~ v(0, 1), v(0, x) ~ sinpi(x),
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    @named nested_pt = PDESystem(eqs_n, bcs_pt, domains, [t, x], [u(t, x), v(t, x)])
    sys_pt, _ = symbolic_discretize(nested_pt, MOLFiniteDifference([x => 0.1], t))
    @test narrayeqs_interior(sys_pt) == 2
    @test !any(has_time_literal_leftover, get_eqs(sys_pt))
    u_pt = only(
        filter(get_eqs(sys_pt)) do eq
            isinterioreq(eq) && isarrayeq(eq) && occursin("array_const_field", string(eq))
        end
    )
    @test all(iszero, held_ic_field(u_pt))

    # `v(0, x) + v(0, 1)` binds the point; without the bind this is 2 sinpi(x).
    bcs_sum = [
        u(0, x) ~ v(0, x) + v(0, 1), v(0, x) ~ sinpi(x),
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    @named nested_sum = PDESystem(eqs_n, bcs_sum, domains, [t, x], [u(t, x), v(t, x)])
    sys_sum, _ = symbolic_discretize(nested_sum, MOLFiniteDifference([x => 0.1], t))
    @test narrayeqs_interior(sys_sum) == 2
    @test !any(has_time_literal_leftover, get_eqs(sys_sum))
    u_sum = only(
        filter(get_eqs(sys_sum)) do eq
            isinterioreq(eq) && isarrayeq(eq) && occursin("array_const_field", string(eq))
        end
    )
    @test held_ic_field(u_sum) == sinpi.(interior_x(0.1))
end

@testset "Time-literal in interior on a nonuniform grid" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0, x)
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    gridvec = [0.5 * (1 - cospi(i / 20)) for i in 0:20]
    sol_arr, sys_arr = solve_discretized(pdesys, [x => gridvec], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys_arr))
end

@testset "Time-literal as upwind coefficient stays in array form" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)

    eq = Dt(u(t, x)) ~ -u(0, x) * Dx(u(t, x))
    bcs = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ exp(-t)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys))

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end

@testset "Time-literal in a periodic direction stays in array form" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + u(0, x)
    bcs = [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    dxs = [x => 0.05]
    disc = MOLFiniteDifference(dxs, t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    @test !any(has_time_literal_leftover, get_eqs(sys))

    prob = ode_discretize(pdesys, disc)
    du = similar(prob.u0)
    prob.f(du, prob.u0, prob.p, 0.0)
    @test all(isfinite, du)
    @test maximum(abs.(du)) > 0
    sol = solve(prob, Rodas4())
    @test SciMLBase.successful_retcode(sol)
end


# Staggered grids: each variable's alignment fixes its interior stencil taps, so the
# interior collapses to one array equation per PDE. Staggered problems build
# SplitODEProblems without symbolic indexing, so solutions are compared positionally.
function staggered_wave(dx; periodic = false)
    @parameters t x
    @variables ρ(..) ϕ(..)
    Dt = Differential(t)
    Dx = Differential(x)
    a = 5.0
    L = 2.0
    eq = [
        Dt(ρ(t, x)) + Dx(ϕ(t, x)) ~ 0,
        Dt(ϕ(t, x)) + a^2 * Dx(ρ(t, x)) ~ 0,
    ]
    bcs = if periodic
        [
            ρ(0, x) ~ exp(-(x - L / 2)^2), ϕ(0.0, x) ~ 0.0,
            ρ(t, L) ~ ρ(t, -L), ϕ(t, -L) ~ ϕ(t, L),
        ]
    else
        [
            ρ(0, x) ~ exp(-x^2), ϕ(0.0, x) ~ 0.0,
            Dx(ρ(t, L)) ~ 0.0, ϕ(t, -L) ~ 0.0,
        ]
    end
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(-L, L)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [ρ(t, x), ϕ(t, x)])
    disc = MOLFiniteDifference(
        [x => dx], t; grid_align = MethodOfLines.StaggeredGrid(),
        edge_aligned_var = ϕ(t, x)
    )
    return pdesys, disc
end

@testset "Staggered 1D wave equation, mixed BCs" begin
    pdesys, disc = staggered_wave(0.125)
    sys, _ = symbolic_discretize(pdesys, disc)
    # one array equation per PDE
    @test narrayeqs_interior(sys) == 2

    # equation count is independent of resolution
    pdesys2, disc2 = staggered_wave(0.0625)
    sys2, _ = symbolic_discretize(pdesys2, disc2)
    @test length(get_eqs(sys2)) == length(get_eqs(sys))

    prob_arr = discretize(pdesys, disc)
    dt = (0.125 / 5.0)^2
    sol_arr = solve(prob_arr, SplitEuler(), dt = dt)
    @test successful_retcode(sol_arr)
end

@testset "Staggered 1D wave equation, periodic BCs" begin
    pdesys, disc = staggered_wave(0.125; periodic = true)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 2

    pdesys2, disc2 = staggered_wave(0.0625; periodic = true)
    sys2, _ = symbolic_discretize(pdesys2, disc2)
    @test length(get_eqs(sys2)) == length(get_eqs(sys))

    prob_arr = discretize(pdesys, disc)
    dt = (0.125 / 5.0)^2
    sol_arr = solve(prob_arr, SplitEuler(), dt = dt)
    @test successful_retcode(sol_arr)
end

# Single points (1D boundaries and interfaces, size-1 wrap boxes, frame points, corners
# and extrapolation rows) are one-element slice equations, so the generated residual reads
# no state entry as a scalar; GPU arrays with `allowscalar(false)` reject such reads. Only
# reads of `u` are counted, which is what MethodOfLines controls: ModelingToolkit's DAE
# codegen reads every `du` entry as a scalar, and SymbolicUtils writes one-element output
# regions elementwise, even for slice equations.
function scalar_state_reads(pdesys, disc)
    prob = DAEProblem(pdesys, disc; initializealg = SciMLBase.NoInit())
    ex = string(rgf_body(prob.f.f.f_iip))
    return count(r"___mtkunknowns___\[\d+\]", ex)
end
# `RuntimeGeneratedFunctions.get_expression` is newer than the compat floor.
function rgf_body(
        ::RuntimeGeneratedFunctions.RuntimeGeneratedFunction{A, C, X, I}
    ) where {A, C, X, I}
    return RuntimeGeneratedFunctions._lookup_body(C, I)
end

@testset "Single points are one-element slice equations" begin
    @testset "staggered 1D wave, $bcname, approx_order $ao" for (bcname, flip) in
            [("mixed BCs", false), ("swapped BCs", true)], ao in (2, 4)
        @parameters t x
        @variables ρ(..) ϕ(..)
        Dt = Differential(t)
        Dx = Differential(x)
        L = 2.0
        eq = [
            Dt(ρ(t, x)) + Dx(ϕ(t, x)) ~ 0,
            Dt(ϕ(t, x)) + 25.0 * Dx(ρ(t, x)) ~ 0,
        ]
        # Swapping the ends puts the frame points and the Neumann face where the
        # center-aligned stencil is one-sided (`halfoffsetmap`).
        bcs = [
            ρ(0, x) ~ exp(-x^2), ϕ(0.0, x) ~ 0.0,
            Dx(ρ(t, flip ? -L : L)) ~ 0.0, ϕ(t, flip ? L : -L) ~ 0.0,
        ]
        domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(-L, L)]
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [ρ(t, x), ϕ(t, x)])
        disc = MOLFiniteDifference(
            [x => 0.2], t; approx_order = ao,
            grid_align = MethodOfLines.StaggeredGrid(), edge_aligned_var = ϕ(t, x)
        )
        sys, _ = symbolic_discretize(pdesys, disc)
        # boundary and frame rows included: no scalar equation remains
        @test all(e -> isarrayeq(e) || issinglepointeq(e), get_eqs(sys))
        @test any(issinglepointeq, get_eqs(sys))
        @test scalar_state_reads(pdesys, disc) == 0

        # the slice-form residual itself, unscalarized
        @test successful_retcode(solve(DAEProblem(pdesys, disc)))
    end

    @parameters t x y r
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dr = Differential(r)
    tx = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    heat(bcs, name) = PDESystem(Dt(u(t, x)) ~ Dxx(u(t, x)), bcs, tx, [t, x], [u(t, x)]; name)
    adv(rhs, bcs, name) = PDESystem(Dt(u(t, x)) ~ rhs, bcs, tx, [t, x], [u(t, x)]; name)
    inflow = [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0]
    # more than 16 points: smaller outputs are scalarized by codegen anyway
    dx = [x => 0.05]
    cases = [
        "1D Dirichlet and Neumann boundaries" => (
            heat([u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, Dx(u(t, 1)) ~ 0.0], :heat1),
            MOLFiniteDifference(dx, t),
        ),
        # one-sided centered stencils at the points next to each boundary
        "centered frame points, approx_order 4" => (
            heat([u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, Dx(u(t, 1)) ~ 0.0], :heat4),
            MOLFiniteDifference(dx, t; approx_order = 4),
        ),
        # the outflow end has no boundary condition
        "upwind extrapolation row" => (
            adv(-Dx(u(t, x)), inflow, :advup), MOLFiniteDifference(dx, t),
        ),
        "WENO frame points and extrapolation rows" => (
            adv(-Dx(u(t, x)), inflow, :advweno),
            MOLFiniteDifference(dx, t; advection_scheme = WENOScheme()),
        ),
        "nonlinear laplacian frame points" => (
            adv(
                Dx(u(t, x)^2 * Dx(u(t, x))),
                [u(0, x) ~ 1 + sinpi(x), u(t, 0) ~ 1.0, Dx(u(t, 1)) ~ 0.0], :nllap
            ),
            MOLFiniteDifference(dx, t; approx_order = 4),
        ),
        "spherical laplacian frame points" => (
            PDESystem(
                Dt(u(t, r)) ~ 1 / r^2 * Dr(r^2 * Dr(u(t, r))),
                [u(0, r) ~ sinpi(r), Dr(u(t, 0.1)) ~ 0.0, u(t, 1) ~ 0.0],
                [t ∈ Interval(0.0, 0.1), r ∈ Interval(0.1, 1.0)], [t, r], [u(t, r)];
                name = :sph
            ),
            MOLFiniteDifference([r => 0.05], t; approx_order = 4),
        ),
        # size-1 wrap boxes and the single-point interface
        "1D periodic" => (
            heat([u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)], :heatp),
            MOLFiniteDifference(dx, t),
        ),
        "2D corners" => (
            PDESystem(
                Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)),
                [
                    u(0, x, y) ~ 0.0, u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
                    u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
                ],
                [tx; y ∈ Interval(0.0, 1.0)], [t, x, y], [u(t, x, y)]; name = :heat2
            ),
            MOLFiniteDifference([x => 0.2, y => 0.2], t),
        ),
    ]
    @testset "$name" for (name, (pdesys, disc)) in cases
        sys, _ = symbolic_discretize(pdesys, disc)
        @test all(e -> isarrayeq(e) || issinglepointeq(e), get_eqs(sys))
        @test any(issinglepointeq, get_eqs(sys))
        @test scalar_state_reads(pdesys, disc) == 0
    end
end

@testset "2D mixed derivative" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxy = Differential(x) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + 0.5 * Dxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # Fourth order widens both stencils of the tensor product at once
    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.1, y => 0.1], t; disc_kwargs = (; approx_order = 4)
    )
    # one-sided layers 2 and 10 in each direction: four frame strips, single corners
    @test narrayeqs_interior(sys_arr) == 5
end

@testset "2D mixed derivative with a variable coefficient" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxy = Differential(x) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) +
        (0.3 + 0.2 * x * y) * Dxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Mixed derivative on a nonuniform grid" begin
    # The interior weights of both factors vary from point to point, so the tensor product
    # weight is a numeric array rather than a scalar.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxy = Differential(x) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + 0.5 * Dxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    xgrid = collect(range(0.0, 1.0, length = 11)) .^ 1.2
    ygrid = collect(range(0.0, 1.0, length = 11)) .^ 0.9
    sol_arr, sys_arr = solve_discretized(pdesys, [x => xgrid, y => ygrid], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Mixed derivative with a periodic direction" begin
    # Both axes of the tensor product wrap independently, as `mixed_central_difference`
    # does with the two `bwrap`ped tap sets it takes the product of.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxy = Differential(x) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + 0.5 * Dxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(2x) * sinpi(y),
        u(t, 0, y) ~ u(t, 1, y), Dx(u(t, 0, y)) ~ Dx(u(t, 1, y)),
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    # one box per band of the periodic decomposition, a count independent of the grid
    @test narrayeqs_interior(sys_arr) == 2
end

@testset "3D mixed derivative" begin
    @parameters t x y z
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dzz = Differential(z)^2
    Dxz = Differential(x) * Differential(z)

    eq = Dt(u(t, x, y, z)) ~ Dxx(u(t, x, y, z)) + Dyy(u(t, x, y, z)) +
        Dzz(u(t, x, y, z)) + 0.4 * Dxz(u(t, x, y, z))
    bcs = [
        u(0, x, y, z) ~ sinpi(x) * sinpi(y) * sinpi(z),
        u(t, 0, y, z) ~ 0.0, u(t, 1, y, z) ~ 0.0,
        u(t, x, 0, z) ~ 0.0, u(t, x, 1, z) ~ 0.0,
        u(t, x, y, 0) ~ 0.0, u(t, x, y, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.02), x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0), z ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y, z], [u(t, x, y, z)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2, z => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Mixed derivative alone sets the band width" begin
    # `Dx(Dy(u))` reaches along `x` with the centered first order stencil, which at higher
    # approximation orders is wider than the winding stencil the order 1 entry of
    # `pdeorders` would otherwise select. With nothing else in the equation to widen the
    # band, that is what has to set it, or the array form reaches past the grid and the
    # whole equation degrades to pointwise.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxy = Differential(x) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    # the core, plus one frame strip per one-sided layer (boundary_point_count - 1 per
    # end and direction: 0, 1, 2)
    for (order, n) in ((2, 1), (4, 5), (6, 9))
        sol_arr, sys_arr = solve_discretized(
            pdesys, [x => 0.05, y => 0.05], t; disc_kwargs = (; approx_order = order)
        )
        @test narrayeqs_interior(sys_arr) == n
    end
end

@testset "2D higher mixed derivatives" begin
    # `(Differential(x)^m * Differential(y)^n)(u)` is the same tensor product as
    # `Dx(Dy(u))`, with the centered operators of orders `m` and `n`. Bare high-order
    # mixed terms are not dissipative (`u_xxyy` grows like π⁴u), so the solve cases
    # sit next to `Dxx + Dyy` the way the first-order mixed tests do.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    ops = (
        (Differential(x)^2) * Differential(y),
        Differential(x) * (Differential(y)^2),
        (Differential(x)^2) * (Differential(y)^2),
        (Differential(x)^3) * Differential(y),
    )
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    # `Dx^3 Dy`: the order-3 winding stencils keep the core to x = 4:8, so x layers 2, 3,
    # 9 and 10 are frame strips over the whole y interior
    for (Dmix, n) in zip(ops, (1, 1, 1, 5))
        eq = Dt(u(t, x, y)) ~ Dmix(u(t, x, y))
        @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
        disc = MOLFiniteDifference([x => 0.1, y => 0.1], t)
        sys, _ = symbolic_discretize(pdesys, disc)
        @test narrayeqs_interior(sys) == n
    end

    Dxxy = (Differential(x)^2) * Differential(y)
    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + 0.5 * Dxxy(u(t, x, y))
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1

    # Fourth and sixth order widen both factors of `Dxxy` at once
    # one frame strip per one-sided layer: 1 or 2 per end and direction
    for (order, n) in ((4, 5), (6, 9))
        sol_arr, sys_arr = solve_discretized(
            pdesys, [x => 0.05, y => 0.05], t; disc_kwargs = (; approx_order = order)
        )
        @test sol_arr.retcode == SciMLBase.ReturnCode.Success
        @test narrayeqs_interior(sys_arr) == n
    end
end

@testset "2D higher mixed derivative with a variable coefficient" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxxy = (Differential(x)^2) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) +
        (0.3 + 0.2 * x * y) * Dxxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Higher mixed derivative on a nonuniform grid" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxxy = (Differential(x)^2) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + 0.5 * Dxxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    xgrid = collect(range(0.0, 1.0, length = 11)) .^ 1.2
    ygrid = collect(range(0.0, 1.0, length = 11)) .^ 0.9
    sol_arr, sys_arr = solve_discretized(pdesys, [x => xgrid, y => ygrid], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Higher mixed derivative with a periodic direction" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dxxy = (Differential(x)^2) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + 0.5 * Dxxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(2x) * sinpi(y),
        u(t, 0, y) ~ u(t, 1, y), Dx(u(t, 0, y)) ~ Dx(u(t, 1, y)),
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.1, y => 0.1], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) >= 1

    # Wrap-box count follows the stencil width, not the grid resolution. Total
    # `get_eqs` still grows here: the Dirichlet y-frame is pointwise along x.
    disc2 = MOLFiniteDifference([x => 0.05, y => 0.05], t)
    sys_arr2, _ = symbolic_discretize(pdesys, disc2)
    @test narrayeqs_interior(sys_arr2) == narrayeqs_interior(sys_arr)

    # Doubly periodic: no Dirichlet frame, so the total equation count is O(stencil).
    bcs_pp = [
        u(0, x, y) ~ sinpi(2x) * sinpi(2y),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ u(t, x, 1),
    ]
    @named pdesys_pp = PDESystem(eq, bcs_pp, domains, [t, x, y], [u(t, x, y)])
    counts = map([8, 16]) do n
        disc = MOLFiniteDifference([x => 1 / (n - 1), y => 1 / (n - 1)], t)
        sys, _ = symbolic_discretize(pdesys_pp, disc)
        (; n = length(get_eqs(sys)), narr = narrayeqs_interior(sys))
    end
    @test counts[1].n == counts[2].n
    @test counts[1].narr >= 1
    @test counts[1].narr == counts[2].narr
end

@testset "3D higher mixed derivative" begin
    @parameters t x y z
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dzz = Differential(z)^2
    Dxxz = (Differential(x)^2) * Differential(z)

    eq = Dt(u(t, x, y, z)) ~ Dxx(u(t, x, y, z)) + Dyy(u(t, x, y, z)) +
        Dzz(u(t, x, y, z)) + 0.4 * Dxxz(u(t, x, y, z))
    bcs = [
        u(0, x, y, z) ~ sinpi(x) * sinpi(y) * sinpi(z),
        u(t, 0, y, z) ~ 0.0, u(t, 1, y, z) ~ 0.0,
        u(t, x, 0, z) ~ 0.0, u(t, x, 1, z) ~ 0.0,
        u(t, x, y, 0) ~ 0.0, u(t, x, y, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.02), x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0), z ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y, z], [u(t, x, y, z)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2, z => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Higher mixed derivative alone sets the band width" begin
    # `Dx^3(Dy(u))` reaches along `x` with the centered third-order stencil, which is
    # wider than the winding stencil the order-3 entry of `pdeorders` would select.
    # With nothing else in the equation to widen the band, that is what has to set it.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxxxy = (Differential(x)^3) * Differential(y)

    eq = Dt(u(t, x, y)) ~ Dxxxy(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    # the core plus one frame strip per layer outside it: x layers 2, 2, 3 per end (the
    # order-3 winding stencils, then the centered boundary_point_count), y layers 0, 1, 2
    for (order, n) in ((2, 5), (4, 7), (6, 11))
        disc = MOLFiniteDifference(
            [x => 0.05, y => 0.05], t; approx_order = order
        )
        sys_arr, _ = symbolic_discretize(pdesys, disc)
        @test narrayeqs_interior(sys_arr) == n
    end
end

@testset "Higher mixed derivative manufactured solution" begin
    # u = sin(πx) sin(πy) is steady for Dt(u) ~ u_xxy + π³ sin(πx) cos(πy)
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxxy = (Differential(x)^2) * Differential(y)

    eq = Dt(u(t, x, y)) ~
        Dxxy(u(t, x, y)) + (pi^3) * sinpi(x) * cospi(y)
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05, y => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
    xdisc = sol_arr[x]
    ydisc = sol_arr[y]
    exact = [sinpi(xi) * sinpi(yi) for xi in xdisc, yi in ydisc]
    @test maximum(abs.(sol_arr[u(t, x, y)][end, :, :] .- exact)) < 5.0e-2
end

@testset "Fallback: three-direction mixed derivative without transform" begin
    # `Dx(Dy(Dz(u)))` is not a two-direction mixed term. With transformation off it
    # reaches `arrayify` unhandled and must fall back rather than error.
    @parameters t x y z
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    Dz = Differential(z)

    eq = Dt(u(t, x, y, z)) ~ Dx(Dy(Dz(u(t, x, y, z))))
    bcs = [
        u(0, x, y, z) ~ sinpi(x) * sinpi(y) * sinpi(z),
        u(t, 0, y, z) ~ 0.0, u(t, 1, y, z) ~ 0.0,
        u(t, x, 0, z) ~ 0.0, u(t, x, 1, z) ~ 0.0,
        u(t, x, y, 0) ~ 0.0, u(t, x, y, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0), z ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y, z], [u(t, x, y, z)])

    disc = MOLFiniteDifference(
        [x => 0.2, y => 0.2, z => 0.2], t; should_transform = false
    )
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 0
end

# Numeric arrays / `array_literal`s are data, not a growing symbolic scheme.
function scheme_treesize(x)
    x = Symbolics.unwrap(x)
    x isa AbstractArray && return 1
    SymbolicUtils.iscall(x) || return 1
    op = SymbolicUtils.operation(x)
    if op === SymbolicUtils.array_literal ||
            (op isa Function && nameof(op) === :array_literal)
        return 1
    end
    return 1 + sum(scheme_treesize, SymbolicUtils.arguments(x); init = 0)
end
eq_scheme_size(eq) = scheme_treesize(eq.lhs) + scheme_treesize(eq.rhs)

function trap_scan(u, dx)
    n = length(u)
    I = zeros(eltype(u), n)
    for k in 2:n
        Δ = dx isa Number ? dx : dx[k - 1]
        I[k] = I[k - 1] + (Δ / 2) * (u[k - 1] + u[k])
    end
    return I
end

@testset "1D cumulative integral is a slice reduction" begin
    @parameters t x
    @variables integrand(..) cumuSum(..)
    xmin = 0.0
    xmax = 2.0 * pi
    Ix = Integral(x in DomainSets.ClosedInterval(xmin, x))
    eqs = [cumuSum(t, x) ~ Ix(integrand(t, x)), integrand(t, x) ~ t * cos(x)]
    bcs = [cumuSum(0, x) ~ 0.0, integrand(0, x) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(xmin, xmax)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [integrand(t, x), cumuSum(t, x)])

    counts = map([11, 41]) do n
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => n], t))
        scan = only(filter(eq -> occursin("axis_cumsum", string(eq)), get_eqs(sys)))
        (narrayeqs(sys), eq_scheme_size(scan))
    end
    @test counts[1][1] == counts[2][1] == 2
    @test counts[1][2] == counts[2][2]

    disc = MOLFiniteDifference([x => 21], t)
    prob = discretize(pdesys, disc)
    @test prob isa SciMLBase.DAEProblem
    sol = solve(prob)
    @test SciMLBase.successful_retcode(sol)
    xdisc = sol[x]
    exact = [ti * sin(xi) for ti in sol[t], xi in xdisc]
    @test sol[cumuSum(t, x)] ≈ exact atol = 0.36
    dx = xdisc[2] - xdisc[1]
    @test sol[cumuSum(t, x)][end, :] ≈ trap_scan(sol[integrand(t, x)][end, :], dx) atol = 1.0e-10
end

@testset "Nonuniform cumulative integral stays a slice" begin
    @parameters t x
    @variables integrand(..) cumuSum(..)
    xmin = 0.0
    xmax = 2.0 * pi
    Ix = Integral(x in DomainSets.ClosedInterval(xmin, x))
    eqs = [cumuSum(t, x) ~ Ix(integrand(t, x)), integrand(t, x) ~ t * cos(x)]
    bcs = [cumuSum(0, x) ~ 0.0, integrand(0, x) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(xmin, xmax)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [integrand(t, x), cumuSum(t, x)])

    counts = map([11, 31]) do n
        xs = collect(range(xmin, xmax; length = n))
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => xs], t))
        scan = only(filter(eq -> occursin("axis_cumsum", string(eq)), get_eqs(sys)))
        (narrayeqs(sys), eq_scheme_size(scan))
    end
    @test counts[1][1] == counts[2][1] == 2
    @test counts[1][2] == counts[2][2]

    xs = collect(range(xmin, xmax; length = 21))
    sol = solve(discretize(pdesys, MOLFiniteDifference([x => xs], t)))
    @test SciMLBase.successful_retcode(sol)
    dxs = diff(collect(sol[x]))
    @test sol[cumuSum(t, x)][end, :] ≈ trap_scan(sol[integrand(t, x)][end, :], dxs) atol = 1.0e-10
end

@testset "2D cumulative integral along one axis" begin
    @parameters t x y
    @variables u(..) cumuSum(..)
    Ixc = Integral(x in DomainSets.ClosedInterval(0.0, x))
    eqs = [cumuSum(t, x, y) ~ Ixc(u(t, x, y)), u(t, x, y) ~ t * cos(x) * sinpi(y)]
    bcs = [cumuSum(0, x, y) ~ 0.0, u(0, x, y) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), cumuSum(t, x, y)])

    counts = map([(8, 6), (16, 10)]) do (nx, ny)
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => nx, y => ny], t))
        scan = only(filter(eq -> occursin("axis_cumsum", string(eq)), get_eqs(sys)))
        (narrayeqs(sys), eq_scheme_size(scan))
    end
    @test counts[1][1] == counts[2][1] == 2
    @test counts[1][2] == counts[2][2]
end

@testset "PIDE: wrapped cumulative plus first-order derivative" begin
    @parameters t x
    @variables u(..) cumuSum(..)
    Dt = Differential(t)
    Dx = Differential(x)
    xmin = 0.0
    xmax = 2.0 * pi
    Ix = Integral(x in DomainSets.ClosedInterval(xmin, x))
    eqs = [
        cumuSum(t, x) ~ Ix(u(t, x)),
        Dt(u(t, x)) + 2 * u(t, x) + 5 * Dx(cumuSum(t, x)) ~ 1,
    ]
    bcs = [u(0.0, x) ~ cos(x), Dx(u(t, xmin)) ~ 0.0, Dx(u(t, xmax)) ~ 0]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(xmin, xmax)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), cumuSum(t, x)])

    counts = map([12, 24]) do n
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => n], t))
        (
            narrayeqs(sys), narrayeqs_interior(sys),
            eq_scheme_size(only(filter(eq -> occursin("axis_cumsum", string(eq)), get_eqs(sys)))),
        )
    end
    @test counts[1][1] == counts[2][1]
    @test counts[1][2] == counts[2][2] == 1
    @test counts[1][3] == counts[2][3]

    sol = solve(discretize(pdesys, MOLFiniteDifference([x => 16], t)))
    @test SciMLBase.successful_retcode(sol)
end

@testset "Integral and central diffusion in one equation" begin
    @parameters t x
    @variables u(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, x))
    eq = Dt(u(t, x)) ~ Dxx(u(t, x)) + Ix(u(t, x))
    bcs = [u(0, x) ~ cos(x), u(t, 0) ~ 1.0, u(t, 2π) ~ 1.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 2π)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

    sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => 16], t))
    @test narrayeqs_interior(sys) == 1
    int = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
    @test occursin("axis_cumsum", string(int))
end

@testset "0D whole-domain integral is a compact sum" begin
    @parameters t x
    @variables integrand(..) cumuSum(..)
    xmin = 0.0
    xmax = 2.0 * pi
    Ix = Integral(x in DomainSets.ClosedInterval(xmin, xmax))
    eqs = [cumuSum(t) ~ Ix(integrand(t, x)), integrand(t, x) ~ t * cos(x)]
    bcs = [cumuSum(0) ~ 0.0, integrand(0, x) ~ 0.0]
    domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(xmin, xmax)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [integrand(t, x), cumuSum(t)])

    counts = map([11, 41]) do n
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => n], t))
        zeq = only(filter(eq -> occursin("cumuSum", string(eq)), get_eqs(sys)))
        (narrayeqs(sys), !isarrayeq(zeq), eq_scheme_size(zeq))
    end
    @test counts[1][1] == counts[2][1] == 1
    @test counts[1][2] && counts[2][2]
    @test counts[1][3] == counts[2][3]

    sol = solve(discretize(pdesys, MOLFiniteDifference([x => 21], t)))
    @test SciMLBase.successful_retcode(sol)
    @test sol[cumuSum(t)] ≈ zeros(length(sol[t])) atol = 0.3
end

@testset "Rank-dropping whole-domain integral (sum along one axis)" begin
    @parameters t x y
    @variables u(..) v(..)
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, 1.0))
    eqs = [v(t, y) ~ Ix(u(t, x, y)), u(t, x, y) ~ t * cos(x) * sinpi(y)]
    bcs = [v(0, y) ~ 0.0, u(0, x, y) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, y)])

    counts = map([(8, 6), (16, 10)]) do (nx, ny)
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => nx, y => ny], t))
        red = only(filter(eq -> occursin("axis_sum", string(eq)), get_eqs(sys)))
        (narrayeqs(sys), eq_scheme_size(red))
    end
    @test counts[1][1] == counts[2][1] == 2
    @test counts[1][2] == counts[2][2]

    eqs_y = [
        v(t, x) ~ Integral(y in DomainSets.ClosedInterval(0.0, 1.0))(u(t, x, y)),
        u(t, x, y) ~ t * cos(x) * sinpi(y),
    ]
    bcs_y = [v(0, x) ~ 0.0, u(0, x, y) ~ 0.0]
    @named pdesys_y = PDESystem(eqs_y, bcs_y, domains, [t, x, y], [u(t, x, y), v(t, x)])
    sys_y, _ = symbolic_discretize(pdesys_y, MOLFiniteDifference([x => 8, y => 6], t))
    @test narrayeqs(sys_y) == 2
    @test any(eq -> occursin("axis_sum", string(eq)), get_eqs(sys_y))

    sys4, _ = symbolic_discretize(
        pdesys, MOLFiniteDifference([x => 10, y => 8], t; approx_order = 4)
    )
    @test any(eq -> occursin("axis_sum", string(eq)), get_eqs(sys4))
end

@testset "SIR-age: 0D lift keeps the spatial equation in slice form" begin
    β = 0.0005
    γ = 0.25
    @parameters t a
    @variables S(..) I(..) R(..)
    Dt = Differential(t)
    Da = Differential(a)
    Ia = Integral(a in DomainSets.ClosedInterval(0.0, 40.0))
    eqs = [
        Dt(S(t)) ~ -β * S(t) * Ia(I(a, t)),
        Dt(I(a, t)) + Da(I(a, t)) ~ -γ * I(a, t),
        Dt(R(t)) ~ γ * Ia(I(a, t)),
    ]
    bcs = [
        S(0) ~ 990.0,
        I(0, t) ~ β * S(t) * Ia(I(a, t)),
        I(a, 0) ~ 10.0 / 40.0,
        R(0) ~ 0.0,
    ]
    @named pdesys = PDESystem(
        eqs, bcs, [t ∈ (0.0, 1.0), a ∈ (0.0, 40.0)], [a, t], [S(t), I(a, t), R(t)]
    )

    counts = map([10, 20]) do n
        sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([a => n], t))
        eqs_out = get_eqs(sys)
        Seq = only(
            filter(
                eq -> occursin("Differential(t", string(eq)) && occursin("S(t)", string(eq)) &&
                    !isarrayeq(eq), eqs_out
            )
        )
        Req = only(
            filter(
                eq -> occursin("Differential(t", string(eq)) && occursin("R(t)", string(eq)),
                eqs_out
            )
        )
        (
            narrayeqs_interior(sys), length(eqs_out),
            eq_scheme_size(Seq), eq_scheme_size(Req),
            occursin("array_weight_scale", string(Seq)),
            occursin("array_weight_scale", string(Req)),
        )
    end
    @test counts[1][1] == counts[2][1] == 1
    @test counts[1][2] == counts[2][2]
    @test counts[1][3] == counts[2][3]
    @test counts[1][4] == counts[2][4]
    @test counts[1][5] && counts[2][5]
    @test counts[1][6] && counts[2][6]

    sol = solve(discretize(pdesys, MOLFiniteDifference([a => 16], t)))
    @test SciMLBase.successful_retcode(sol)
end

@testset "Fallback: stationary system with an integral" begin
    @parameters x
    @variables u(..) I(..)
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, x))
    @named pdesys = PDESystem(
        [I(x) ~ Ix(u(x)), u(x) ~ cos(x)], [I(0) ~ 0.0],
        [x ∈ Interval(0.0, 1.0)], [x], [u(x), I(x)]
    )
    sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => 8]))
    @test narrayeqs(sys) == 0
end

@testset "Higher mixed derivative and integral stay in slice form" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dxxy = (Differential(x)^2) * Differential(y)
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, x))
    eq = Dt(u(t, x, y)) ~ Dxxy(u(t, x, y)) + Ix(u(t, x, y))
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y], [u(t, x, y)])
    sys, _ = symbolic_discretize(pdesys, MOLFiniteDifference([x => 0.2, y => 0.2], t))
    @test narrayeqs_interior(sys) == 1
    int = only(filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys)))
    @test occursin("axis_cumsum", string(int))
end

@testset "Fallback: three-direction mixed still falls back with an integral" begin
    @parameters t x y z
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    Dz = Differential(z)
    Ix = Integral(x in DomainSets.ClosedInterval(0.0, x))
    eq = Dt(u(t, x, y, z)) ~ Dx(Dy(Dz(u(t, x, y, z)))) + Ix(u(t, x, y, z))
    bcs = [
        u(0, x, y, z) ~ sinpi(x) * sinpi(y) * sinpi(z),
        u(t, 0, y, z) ~ 0.0, u(t, 1, y, z) ~ 0.0,
        u(t, x, 0, z) ~ 0.0, u(t, x, 1, z) ~ 0.0,
        u(t, x, y, 0) ~ 0.0, u(t, x, y, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.01), x ∈ Interval(0.0, 1.0),
        y ∈ Interval(0.0, 1.0), z ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eq, bcs, domains, [t, x, y, z], [u(t, x, y, z)])
    disc = MOLFiniteDifference(
        [x => 0.2, y => 0.2, z => 0.2], t; should_transform = false
    )
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 0
end

@testset "1D two-domain nonlinear laplacian" begin
    @parameters t x1 x2
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)
    D1(c) = 1 + c / 10
    D2(c) = 1 / 10 + c / 10

    eqs = [
        Dt(c1(t, x1)) ~ Dx1(D1(c1(t, x1)) * Dx1(c1(t, x1))),
        Dt(c2(t, x2)) ~ Dx2(D2(c2(t, x2)) * Dx2(c2(t, x2))),
    ]
    bcs = [
        c1(0, x1) ~ 1 + cospi(2 * x1),
        c2(0, x2) ~ 1 + cospi(2 * x2),
        Dx1(c1(t, 0)) ~ 0,
        c1(t, 0.5) ~ c2(t, 0.5),
        -D1(c1(t, 0.5)) * Dx1(c1(t, 0.5)) ~ -D2(c2(t, 0.5)) * Dx2(c2(t, 0.5)),
        Dx2(c2(t, 1)) ~ 0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [c1(t, x1), c2(t, x2)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x1 => 0.05, x2 => 0.05], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 2
end

@testset "Three-domain interface chain" begin
    @parameters t x1 x2 x3
    @variables c1(..) c2(..) c3(..)
    Dt = Differential(t)
    Dxx1 = Differential(x1)^2
    Dxx2 = Differential(x2)^2
    Dxx3 = Differential(x3)^2

    eqs = [
        Dt(c1(t, x1)) ~ Dxx1(c1(t, x1)),
        Dt(c2(t, x2)) ~ Dxx2(c2(t, x2)),
        Dt(c3(t, x3)) ~ Dxx3(c3(t, x3)),
    ]
    bcs = [
        c1(0, x1) ~ sinpi(3x1),
        c2(0, x2) ~ sinpi(3x2),
        c3(0, x3) ~ sinpi(3x3),
        c1(t, 0) ~ 0.0,
        c1(t, 1 / 3) ~ c2(t, 1 / 3),
        c2(t, 2 / 3) ~ c3(t, 2 / 3),
        c3(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05),
        x1 ∈ Interval(0.0, 1 / 3),
        x2 ∈ Interval(1 / 3, 2 / 3),
        x3 ∈ Interval(2 / 3, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2, x3], [c1(t, x1), c2(t, x2), c3(t, x3)]
    )

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x1 => 1 / 12, x2 => 1 / 12, x3 => 1 / 12], t
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 3
end

@testset "2D two-domain interface" begin
    @parameters t x1 x2 y
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dxx1 = Differential(x1)^2
    Dxx2 = Differential(x2)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(c1(t, x1, y)) ~ Dxx1(c1(t, x1, y)) + Dyy(c1(t, x1, y)),
        Dt(c2(t, x2, y)) ~ Dxx2(c2(t, x2, y)) + Dyy(c2(t, x2, y)),
    ]
    bcs = [
        c1(0, x1, y) ~ sinpi(2x1) * sinpi(y),
        c2(0, x2, y) ~ sinpi(2x2) * sinpi(y),
        c1(t, 0, y) ~ 0.0,
        c1(t, 0.5, y) ~ c2(t, 0.5, y),
        -Differential(x1)(c1(t, 0.5, y)) ~ -Differential(x2)(c2(t, 0.5, y)),
        c2(t, 1, y) ~ 0.0,
        c1(t, x1, 0) ~ 0.0, c1(t, x1, 1) ~ 0.0,
        c2(t, x2, 0) ~ 0.0, c2(t, x2, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05),
        x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2, y], [c1(t, x1, y), c2(t, x2, y)]
    )

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x1 => 0.1, x2 => 0.1, y => 0.1], t
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) >= 2
    # Identification is algebraic: the two faces share a value at the seam.
    @test sol_arr[c1(t, x1, y)][end, end, :] ≈ sol_arr[c2(t, x2, y)][end, 1, :] atol = 1.0e-8
    # identification face + flux face are slices, so the equation count and the
    # face-scheme size are independent of the transverse resolution
    counts = map([8, 16]) do ny
        sys, _ = symbolic_discretize(
            pdesys, MOLFiniteDifference([x1 => 0.1, x2 => 0.1, y => 1 / ny], t)
        )
        eqs = get_eqs(sys)
        iface = filter(
            eq -> !isinterioreq(eq) && isarrayeq(eq) &&
                occursin("c1", string(eq)) && occursin("c2", string(eq)),
            eqs,
        )
        (;
            n = length(eqs), niface = length(iface),
            size = sum(eq_scheme_size, iface; init = 0),
        )
    end
    @test counts[1].n == counts[2].n
    @test counts[1].niface == counts[2].niface == 2
    @test counts[1].size == counts[2].size
end

@testset "2D two-domain in x, periodic in y" begin
    @parameters t x1 x2 y
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dxx1 = Differential(x1)^2
    Dxx2 = Differential(x2)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(c1(t, x1, y)) ~ Dxx1(c1(t, x1, y)) + Dyy(c1(t, x1, y)),
        Dt(c2(t, x2, y)) ~ Dxx2(c2(t, x2, y)) + Dyy(c2(t, x2, y)),
    ]
    bcs = [
        c1(0, x1, y) ~ sinpi(2x1) * sinpi(2y),
        c2(0, x2, y) ~ sinpi(2x2) * sinpi(2y),
        c1(t, 0, y) ~ 0.0,
        c1(t, 0.5, y) ~ c2(t, 0.5, y),
        c2(t, 1, y) ~ 0.0,
        c1(t, x1, 0) ~ c1(t, x1, 1),
        c2(t, x2, 0) ~ c2(t, x2, 1),
    ]
    domains = [
        t ∈ Interval(0.0, 0.05),
        x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2, y], [c1(t, x1, y), c2(t, x2, y)]
    )

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x1 => 0.1, x2 => 0.1, y => 0.1], t
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) >= 2
end

@testset "WENO two-domain interface on nonuniform grids" begin
    @parameters t x1 x2
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [Dt(c1(t, x1)) ~ -Dx1(c1(t, x1)), Dt(c2(t, x2)) ~ -Dx2(c2(t, x2))]
    bcs = [
        c1(0, x1) ~ exp(-100 * (x1 - 0.25)^2),
        c2(0, x2) ~ exp(-100 * (x2 - 0.25)^2),
        c1(t, 0) ~ 0.0,
        c1(t, 0.5) ~ c2(t, 0.5),
        Dx2(c2(t, 1)) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [c1(t, x1), c2(t, x2)])

    g1 = [0.25 * (1 - cospi(i / 20)) for i in 0:20]
    g2 = [0.5 + 0.25 * (1 - cospi(i / 24)) for i in 0:24]
    sol_arr, sys_arr = solve_discretized(
        pdesys, [x1 => g1, x2 => g2], t;
        disc_kwargs = (; advection_scheme = WENOScheme()), solver = SSPRK22(),
        kwsolve = (; dt = 1.0e-3)
    )
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
end

@testset "Fallback: linear operators on a nonuniform two-domain interface" begin
    # First-order upwind on NU two-domain is coordinate-aware on the pointwise path,
    # but the array weights are not; the whole equation stays pointwise.
    @parameters t x1 x2
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [Dt(c1(t, x1)) ~ -Dx1(c1(t, x1)), Dt(c2(t, x2)) ~ -Dx2(c2(t, x2))]
    bcs = [
        c1(0, x1) ~ exp(-80 * (x1 - 0.2)^2),
        c2(0, x2) ~ exp(-80 * (x2 - 0.2)^2),
        c1(t, 0) ~ 0.0,
        c1(t, 0.5) ~ c2(t, 0.5),
        Dx2(c2(t, 1)) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [c1(t, x1), c2(t, x2)])

    g1 = [0.25 * (1 - cospi(i / 16)) for i in 0:16]
    g2 = [0.5 + 0.25 * (1 - cospi(i / 16)) for i in 0:16]
    disc = MOLFiniteDifference([x1 => g1, x2 => g2], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 0
end

@testset "Fallback: nonlinear laplacian coefficient depends on the interface IV" begin
    @parameters t x1 x2
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dx1 = Differential(x1)
    Dx2 = Differential(x2)

    eqs = [
        Dt(c1(t, x1)) ~ Dx1((1 + x1) * c1(t, x1) * Dx1(c1(t, x1))),
        Dt(c2(t, x2)) ~ Dx2((1 + x2) * c2(t, x2) * Dx2(c2(t, x2))),
    ]
    bcs = [
        c1(0, x1) ~ 1 + 0.1 * sinpi(2x1),
        c2(0, x2) ~ 1 + 0.1 * sinpi(2x2),
        c1(t, 0) ~ 1.0,
        c1(t, 0.5) ~ c2(t, 0.5),
        c2(t, 1) ~ 1.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.02), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2], [c1(t, x1), c2(t, x2)])

    disc = MOLFiniteDifference([x1 => 0.05, x2 => 0.05], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 0
end

@testset "2D mixed derivative with a two-domain interface" begin
    @parameters t x1 x2 y
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dxx1 = Differential(x1)^2
    Dxx2 = Differential(x2)^2
    Dyy = Differential(y)^2
    Dxy1 = Differential(x1) * Differential(y)
    Dxy2 = Differential(x2) * Differential(y)

    eqs = [
        Dt(c1(t, x1, y)) ~ Dxx1(c1(t, x1, y)) + Dyy(c1(t, x1, y)) + 0.5 * Dxy1(c1(t, x1, y)),
        Dt(c2(t, x2, y)) ~ Dxx2(c2(t, x2, y)) + Dyy(c2(t, x2, y)) + 0.5 * Dxy2(c2(t, x2, y)),
    ]
    bcs = [
        c1(0, x1, y) ~ 0.0, c2(0, x2, y) ~ 0.0,
        c1(t, 0, y) ~ 0.0,
        c1(t, 0.5, y) ~ c2(t, 0.5, y),
        c2(t, 1, y) ~ 0.0,
        c1(t, x1, 0) ~ 0.0, c1(t, x1, 1) ~ 0.0,
        c2(t, x2, 0) ~ 0.0, c2(t, x2, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05),
        x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x1, x2, y], [c1(t, x1, y), c2(t, x2, y)]
    )

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x1 => 0.1, x2 => 0.1, y => 0.1], t
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) >= 2
end

@testset "2D two-domain interface along y" begin
    # Wrap and face slices must be valid when the interface axis is not the first
    # spatial argument.
    @parameters t x y1 y2
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy1 = Differential(y1)^2
    Dyy2 = Differential(y2)^2

    eqs = [
        Dt(c1(t, x, y1)) ~ Dxx(c1(t, x, y1)) + Dyy1(c1(t, x, y1)),
        Dt(c2(t, x, y2)) ~ Dxx(c2(t, x, y2)) + Dyy2(c2(t, x, y2)),
    ]
    bcs = [
        c1(0, x, y1) ~ sinpi(x) * sinpi(2y1),
        c2(0, x, y2) ~ sinpi(x) * sinpi(2y2),
        c1(t, 0, y1) ~ 0.0, c1(t, 1, y1) ~ 0.0,
        c2(t, 0, y2) ~ 0.0, c2(t, 1, y2) ~ 0.0,
        c1(t, x, 0) ~ 0.0,
        c1(t, x, 0.5) ~ c2(t, x, 0.5),
        c2(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05),
        x ∈ Interval(0.0, 1.0),
        y1 ∈ Interval(0.0, 0.5),
        y2 ∈ Interval(0.5, 1.0),
    ]
    @named pdesys = PDESystem(
        eqs, bcs, domains, [t, x, y1, y2], [c1(t, x, y1), c2(t, x, y2)]
    )

    sol_arr, sys_arr = solve_discretized(
        pdesys, [x => 0.2, y1 => 0.1, y2 => 0.1], t
    )
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) >= 2
    n8 = length(
        get_eqs(
            first(
                symbolic_discretize(
                    pdesys, MOLFiniteDifference([x => 1 / 8, y1 => 0.1, y2 => 0.1], t)
                )
            )
        )
    )
    n16 = length(
        get_eqs(
            first(
                symbolic_discretize(
                    pdesys, MOLFiniteDifference([x => 1 / 16, y1 => 0.1, y2 => 0.1], t)
                )
            )
        )
    )
    @test n8 == n16
end

@testset "Error: two-domain interface with incompatible argument slots" begin
    # Joining c1(t, x1, y) to c2(t, y, x2) puts the interface axis in different
    # CartesianIndex slots. A slice remap would be invented geometry.
    @parameters t x1 x2 y
    @variables c1(..) c2(..)
    Dt = Differential(t)
    Dxx1 = Differential(x1)^2
    Dxx2 = Differential(x2)^2
    Dyy = Differential(y)^2
    eq1 = Dt(c1(t, x1, y)) ~ Dxx1(c1(t, x1, y)) + Dyy(c1(t, x1, y))
    eq2 = Dt(c2(t, y, x2)) ~ Dyy(c2(t, y, x2)) + Dxx2(c2(t, y, x2))
    bcs = [
        c1(0, x1, y) ~ 0.0,
        c2(0, y, x2) ~ 0.0,
        c1(t, 0, y) ~ 0.0,
        c1(t, 0.5, y) ~ c2(t, y, 0.5),
        c2(t, y, 1) ~ 0.0,
        c1(t, x1, 0) ~ 0.0, c1(t, x1, 1) ~ 0.0,
        c2(t, 0, x2) ~ 0.0, c2(t, 1, x2) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05),
        x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    dxs = [x1 => 0.1, x2 => 0.1, y => 0.1]
    for (eqs, deps) in (
            ([eq1, eq2], [c1(t, x1, y), c2(t, y, x2)]),
            ([eq2, eq1], [c2(t, y, x2), c1(t, x1, y)]),
        )
        @named pdesys = PDESystem(eqs, bcs, domains, [t, x1, x2, y], deps)
        @test throws_incompatible_layout(pdesys, dxs, t)
    end
end

function collect_optype(eqs, ::Type{T}) where {T}
    found = Any[]
    function walk(x)
        x = Symbolics.unwrap(x)
        SymbolicUtils.iscall(x) || return
        op = SymbolicUtils.operation(x)
        op isa T && push!(found, x)
        return foreach(walk, SymbolicUtils.arguments(x))
    end
    for eq in eqs
        walk(eq.lhs)
        walk(eq.rhs)
    end
    return found
end

expected_axes(S) = SymbolicUtils.ShapeVecT(map(Base.UnitRange{Int} ∘ Base.OneTo, S))

@testset "Axis alignment primitives keep a concrete array shape" begin
    @variables A[1:3, 1:4]
    data = reshape(collect(1.0:12.0), 3, 4)
    reshape_S = (2, 6)
    perm = (2, 1)
    perm_S = (4, 3)

    slr = MethodOfLines.array_reshape(A, reshape_S)
    slp = MethodOfLines.array_permutedims(A, perm)
    ur = Symbolics.unwrap(slr)
    up = Symbolics.unwrap(slp)

    @test SymbolicUtils.operation(ur) isa MethodOfLines.AxisReshape{2, reshape_S}
    @test SymbolicUtils.symtype(ur) == Array{Real, 2}
    @test SymbolicUtils.shape(ur) == expected_axes(reshape_S)
    @test SymbolicUtils.operation(up) isa MethodOfLines.AxisPermutedims{2, perm, perm_S}
    @test SymbolicUtils.symtype(up) == Array{Real, 2}
    @test SymbolicUtils.shape(up) == expected_axes(perm_S)

    rebuilt_r = SymbolicUtils.term(
        SymbolicUtils.operation(ur), SymbolicUtils.arguments(ur)...
    )
    rebuilt_p = SymbolicUtils.term(
        SymbolicUtils.operation(up), SymbolicUtils.arguments(up)...
    )
    @test SymbolicUtils.symtype(rebuilt_r) == Array{Real, 2}
    @test SymbolicUtils.shape(rebuilt_r) == expected_axes(reshape_S)
    @test SymbolicUtils.symtype(rebuilt_p) == Array{Real, 2}
    @test SymbolicUtils.shape(rebuilt_p) == expected_axes(perm_S)

    @variables B[1:3, 1:4]
    sub_r = Symbolics.substitute(slr, Dict(A => B); fold = Val(false))
    sub_p = Symbolics.substitute(slp, Dict(A => B); fold = Val(false))
    @test SymbolicUtils.symtype(Symbolics.unwrap(sub_r)) == Array{Real, 2}
    @test SymbolicUtils.shape(Symbolics.unwrap(sub_r)) == expected_axes(reshape_S)
    @test SymbolicUtils.symtype(Symbolics.unwrap(sub_p)) == Array{Real, 2}
    @test SymbolicUtils.shape(Symbolics.unwrap(sub_p)) == expected_axes(perm_S)

    @test MethodOfLines.AxisReshape{2, reshape_S}()(data) == reshape(data, reshape_S)
    @test MethodOfLines.AxisPermutedims{2, perm, perm_S}()(data) == permutedims(data, perm)
end

@testset "0D source in a 1D equation stays in array form" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eqs = [
        Dt(u(t, x)) ~ Dxx(u(t, x)) + v(t),
        Dt(v(t)) ~ -v(t),
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0) ~ 1.0,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.05], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Non-zero 0D rhs of a 1D equation stays in array form" begin
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)

    eqs = [
        Dt(u(t, x)) ~ v(t),
        Dt(v(t)) ~ -v(t),
    ]
    bcs = [
        u(0, x) ~ sinpi(x), v(0) ~ 1.0,
        u(t, 0) ~ 0.0, u(t, 1) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t)])

    disc = MOLFiniteDifference([x => 0.05], t)
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
    interiors = filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys))
    @test any(eq -> occursin("broadcast", string(eq)), interiors)
end

@testset "0D source in a 2D equation stays in array form" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + v(t),
        Dt(v(t)) ~ -v(t),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0) ~ 1.0,
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 1
end

@testset "Prefix 1D field in a 2D equation stays in array form" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + v(t, x),
        Dt(v(t, x)) ~ Dxx(v(t, x)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, x) ~ sinpi(x),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
    interiors = filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr))
    @test isempty(collect_optype(interiors, MethodOfLines.AxisReshape))
    @test isempty(collect_optype(interiors, MethodOfLines.AxisPermutedims))
end

@testset "Non-prefix 1D field in a 2D equation stays in array form" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2
    Dy = Differential(y)

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + v(t, y) + Dy(v(t, y)),
        Dt(v(t, y)) ~ Dyy(v(t, y)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, y) ~ sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
    interiors = filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr))
    reshapes = collect_optype(interiors, MethodOfLines.AxisReshape)
    @test !isempty(reshapes)
    for r in reshapes
        @test SymbolicUtils.symtype(r) == Array{Real, 2}
        sh = collect(SymbolicUtils.shape(r))
        @test length(sh) == 2
        @test length(sh[1]) == 1
        @test length(sh[2]) > 1
    end
end

@testset "Non-prefix 1D field varies along y, not x" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)

    eqs = [
        Dt(u(t, x, y)) ~ v(t, y),
        Dt(v(t, y)) ~ 0,
    ]
    bcs = [
        u(0, x, y) ~ 0.0, v(0, y) ~ sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
    uT = sol_arr[u(t, x, y)][end, 2:(end - 1), 2:(end - 1)]
    x_spread = maximum(maximum(uT; dims = 1) .- minimum(uT; dims = 1))
    y_spread = maximum(maximum(uT; dims = 2) .- minimum(uT; dims = 2))
    @test x_spread < 1.0e-8
    @test y_spread > 1.0e-2
end

@testset "Same IVs in different order stay in array form" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + v(t, y, x),
        Dt(v(t, y, x)) ~ Dyy(v(t, y, x)) + Dxx(v(t, y, x)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, y, x) ~ sinpi(x) * sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, y, 0) ~ 0.0, v(t, y, 1) ~ 0.0,
        v(t, 0, x) ~ 0.0, v(t, 1, x) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, y, x)])

    sizes = map([(6, 5), (11, 9)]) do (nx, ny)
        disc = MOLFiniteDifference([x => 1 / (nx - 1), y => 1 / (ny - 1)], t)
        sys, _ = symbolic_discretize(pdesys, disc)
        interiors = filter(eq -> isinterioreq(eq) && isarrayeq(eq), get_eqs(sys))
        perms = collect_optype(interiors, MethodOfLines.AxisPermutedims)
        (;
            narr = narrayeqs_interior(sys),
            size = _interior_treesize(sys),
            nperm = length(perms),
            perms,
        )
    end
    coarse, fine = sizes
    @test coarse.narr == 2
    @test fine.narr == 2
    @test fine.size == coarse.size
    @test coarse.nperm > 0
    @test fine.nperm == coarse.nperm
    for p in coarse.perms
        @test SymbolicUtils.operation(p) isa MethodOfLines.AxisPermutedims{2, (2, 1)}
        @test SymbolicUtils.symtype(p) == Array{Real, 2}
    end
end

@testset "Mixed dimensionality absent from one equation stays in array form" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)),
        Dt(v(t, x)) ~ Dxx(v(t, x)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, x) ~ sinpi(x),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
end

@testset "Prefix-first variable order broadcasts a scalar onto the 2D core" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2

    eqs = [
        Dt(u(t, x, y)) ~ 0,
        Dt(v(t, x)) ~ Dxx(v(t, x)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, x) ~ sinpi(x),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [v(t, x), u(t, x, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 2
end

@testset "Lower-dimensional face BC stays in array form" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)),
        Dt(v(t, y)) ~ Dyy(v(t, y)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, y) ~ 0.0,
        u(t, 0, y) ~ v(t, y), u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, y)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 2
    @test any(eq -> !isinterioreq(eq) && isarrayeq(eq), get_eqs(sys_arr))
end

@testset "Non-prefix field is resolution-independent" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + v(t, y),
        Dt(v(t, y)) ~ Dyy(v(t, y)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, y) ~ sinpi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, y)])

    sizes = map([(6, 5), (11, 9)]) do (nx, ny)
        disc = MOLFiniteDifference([x => 1 / (nx - 1), y => 1 / (ny - 1)], t)
        sys, _ = symbolic_discretize(pdesys, disc)
        (; narr = narrayeqs_interior(sys), size = _interior_treesize(sys))
    end
    coarse, fine = sizes
    @test coarse.narr == 2
    @test fine.narr == 2
    @test fine.size == coarse.size
end

@testset "Fallback: free extra axis of a higher-dimensional field" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)),
        Dt(v(t, x)) ~ Dxx(v(t, x)) + u(t, x, y),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * sinpi(y), v(0, x) ~ sinpi(x),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, x)])

    disc = MOLFiniteDifference([x => 0.25, y => 0.25], t)
    # No well-defined slice against the 1D core. The pointwise path has the
    # same gap (`Idx` cannot invent the extra axis); the system is still
    # produced, with `u` in array form and `v` pointwise.
    vmap = MethodOfLines.VariableMap(pdesys, disc)
    s = MethodOfLines.construct_discrete_space(vmap, disc)
    @test_throws MethodOfLines.ArrayFormFallback MethodOfLines.array_validate_depvar_axes(
        eqs[2], s, [x]
    )
    sys, _ = symbolic_discretize(pdesys, disc)
    @test narrayeqs_interior(sys) == 1
end

@testset "Lower-dimensional field with periodic extra axis of the higher-dimensional variable" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)) + v(t, x),
        Dt(v(t, x)) ~ Dxx(v(t, x)),
    ]
    bcs = [
        u(0, x, y) ~ sinpi(x) * cospi(2y), v(0, x) ~ sinpi(x),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        u(t, x, 0) ~ u(t, x, 1),
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test sol_arr.retcode == SciMLBase.ReturnCode.Success
    @test narrayeqs_interior(sys_arr) == 4
end

@testset "Uncoupled periodic and Dirichlet fields stay in array form" begin
    @parameters t x y
    @variables u(..) v(..)
    Dt = Differential(t)
    Dxx = Differential(x)^2
    Dyy = Differential(y)^2

    eqs = [
        Dt(u(t, x, y)) ~ Dxx(u(t, x, y)) + Dyy(u(t, x, y)),
        Dt(v(t, x)) ~ Dxx(v(t, x)),
    ]
    bcs = [
        u(0, x, y) ~ cospi(2x) * sinpi(y), v(0, x) ~ sinpi(x),
        u(t, 0, y) ~ u(t, 1, y),
        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        v(t, 0) ~ 0.0, v(t, 1) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, 0.05), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x, y], [u(t, x, y), v(t, x)])

    sol_arr, sys_arr = solve_discretized(pdesys, [x => 0.2, y => 0.2], t)
    @test SciMLBase.successful_retcode(sol_arr)
    @test narrayeqs_interior(sys_arr) == 4
end

# SymbolicUtils with fused broadcast codegen fuses `mol_broadcast` like `broadcast`.
if isdefined(SymbolicUtils.Code, :is_elementwise_call)
    struct MOLBroadcastReadVector{T} <: AbstractVector{T}
        values::Vector{T}
        reads::Vector{Int}
    end
    Base.size(v::MOLBroadcastReadVector) = size(v.values)
    function Base.getindex(v::MOLBroadcastReadVector, i::Int)
        push!(v.reads, i)
        return v.values[i]
    end

    @testset "mol_broadcast terms fuse into one broadcast" begin
        function ncalls(ex, f)
            ex isa Expr || return 0
            n = Meta.isexpr(ex, :call) && ex.args[1] === f ? 1 : 0
            return n + sum(a -> ncalls(a, f), ex.args; init = 0)
        end
        @variables a[1:20] b[1:20]
        ex = MethodOfLines.array_noinline_broadcasts(Symbolics.unwrap(a .+ 2 .* b))
        @test SymbolicUtils.operation(ex) === MethodOfLines.mol_broadcast
        av, bv = collect(1.0:20.0), collect(0.5:0.5:10.0)
        evaluate(code, a = av, b = bv) = eval(
            :(
                let a = $a, b = $b
                    $code
                end
            )
        )
        eager = SymbolicUtils.Code.fast_toexpr(ex, Dict{Any, Any}())
        fused = SymbolicUtils.Code.fast_toexpr(ex, Dict{Any, Any}(:fuse_broadcasts => true))
        @test ncalls(eager, MethodOfLines.mol_broadcast) == 2
        @test ncalls(fused, MethodOfLines.mol_broadcast) == 0
        @test ncalls(fused, SymbolicUtils.Code.fused_materialize) == 1
        @test evaluate(fused) == evaluate(eager) == av .+ 2 .* bv
        # Both operands log to one list, so the expected order does not depend on
        # which operand is read first: eager makes two passes, fused makes one.
        reads = Int[]
        traced_av, traced_bv = MOLBroadcastReadVector(av, reads), MOLBroadcastReadVector(bv, reads)
        indices = collect(eachindex(av))
        for (code, expected_reads) in (
                (eager, repeat(indices, 2)), (fused, repeat(indices; inner = 2)),
            )
            empty!(reads)
            @test evaluate(code, traced_av, traced_bv) == av .+ 2 .* bv
            @test reads == expected_reads
        end
    end
end

if isdefined(SymbolicUtils.Code, :is_elementwise_call) &&
        hasfield(Symbolics.CodegenFunctionOptions, :fuse_broadcasts)
    @testset "Fused codegen matches eager residuals on non-staggered systems" begin
        function nfused(ex)
            ex isa Expr || return 0
            f = Meta.isexpr(ex, :call) ? ex.args[1] : nothing
            n = f isa Function && startswith(string(nameof(f)), "fused_materialize") ? 1 : 0
            return n + sum(nfused, ex.args; init = 0)
        end
        @parameters t x y
        @variables u(..)
        Dt = Differential(t)
        Dx = Differential(x)
        Dy = Differential(y)
        Dxx = Differential(x)^2
        Dyy = Differential(y)^2
        tx = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)]
        txy = [tx; y ∈ Interval(0.0, 1.0)]
        ux, uxy = u(t, x), u(t, x, y)
        pde(eq, bcs, doms, ivs, dv) = PDESystem(eq, bcs, doms, ivs, [dv]; name = :pdesys)
        cases = [
            "2D heat, Neumann and Dirichlet faces" => (
                pde(
                    Dt(uxy) ~ Dxx(uxy) + Dyy(uxy),
                    [
                        u(0, x, y) ~ 0.0, u(t, 0, y) ~ 0.0, Dx(u(t, 1, y)) ~ 0.0,
                        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
                    ], txy, [t, x, y], uxy
                ),
                MOLFiniteDifference([x => 0.2, y => 0.2], t),
            ),
            "1D periodic upwind advection" => (
                pde(
                    Dt(ux) ~ -1.5 * Dx(ux), [u(0, x) ~ sinpi(2x), u(t, 0) ~ u(t, 1)],
                    tx, [t, x], ux
                ),
                MOLFiniteDifference([x => 0.1], t),
            ),
            "WENO advection" => (
                pde(Dt(ux) ~ -Dx(ux), [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0], tx, [t, x], ux),
                MOLFiniteDifference([x => 0.1], t; advection_scheme = WENOScheme()),
            ),
            "Nonlinear laplacian" => (
                pde(
                    Dt(ux) ~ Dx(ux^2 * Dx(ux)),
                    [u(0, x) ~ 1 + sinpi(x), u(t, 0) ~ 1.0, Dx(u(t, 1)) ~ 0.0],
                    tx, [t, x], ux
                ),
                MOLFiniteDifference([x => 0.1], t),
            ),
            "2D mixed derivative" => (
                pde(
                    Dt(uxy) ~ Dxx(uxy) + Dyy(uxy) + 0.1 * Dx(Dy(uxy)),
                    [
                        u(0, x, y) ~ 0.0, u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
                        u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
                    ], txy, [t, x, y], uxy
                ),
                MOLFiniteDifference([x => 0.2, y => 0.2], t),
            ),
            "Boundary value in the interior equation" => (
                pde(
                    Dt(ux) ~ Dxx(ux) + u(t, 0) - u(t, 1),
                    [u(0, x) ~ sinpi(x), u(t, 0) ~ 0.5, u(t, 1) ~ 0.0], tx, [t, x], ux
                ),
                MOLFiniteDifference([x => 0.1], t),
            ),
        ]
        @testset "$name" for (name, (pdesys, disc)) in cases
            eager = DAEProblem(pdesys, disc)
            fused = DAEProblem(pdesys, disc; fuse_broadcasts = true)
            @test nfused(rgf_body(eager.f.f.f_iip)) == 0
            @test nfused(rgf_body(fused.f.f.f_iip)) > 0
            u0, du0 = rand(length(eager.u0)), rand(length(eager.u0))
            res_eager, res_fused = similar(u0), similar(u0)
            eager.f(res_eager, du0, u0, eager.p, 0.05)
            fused.f(res_fused, du0, u0, fused.p, 0.05)
            @test res_fused == res_eager
        end
    end
end

@testset "Edge-aligned faces interpolate to the domain edge" begin
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    tmax = 0.05
    exact(t, x, y) = exp(-2pi^2 * t) * sinpi(x) * cospi(y)
    eq = Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))
    # Dirichlet faces in x, Neumann faces in y
    bcs = [
        u(0, x, y) ~ sinpi(x) * cospi(y),
        u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
        Dy(u(t, x, 0)) ~ 0.0, Dy(u(t, x, 1)) ~ 0.0,
    ]
    domains = [
        t ∈ Interval(0.0, tmax), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
    ]
    @named pdesys = PDESystem([eq], bcs, domains, [t, x, y], [u(t, x, y)])

    errs = map((1 / 8, 1 / 16)) do dx
        sol, sys = solve_discretized(
            pdesys, [x => dx, y => dx], t; disc_kwargs = (; grid_align = edge_align)
        )
        @test SciMLBase.successful_retcode(sol)
        # the interior and all four faces stay array equations
        @test narrayeqs(sys) == 5
        # the nodes off the ends of the axes lie outside the domain
        xs, ys = sol[x], sol[y]
        U = sol[u(t, x, y)][end, :, :]
        maximum(
            abs(U[i, k] - exact(tmax, xs[i], ys[k]))
                for i in 2:(length(xs) - 1), k in 2:(length(ys) - 1)
        )
    end
    @test log2(errs[1] / errs[2]) > 1.8
end

@testset "Boundary condition referencing another variable's trace" begin
    # v(t, 1) ~ u(t, 1) is owned by v, and u has no condition at x = 1 (outflow).
    # The trace u(t, 1.0) must become the grid value of u at x = 1.
    @parameters t x
    @variables u(..) v(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dxx = Differential(x)^2
    eqs = [Dt(u(t, x)) ~ -Dx(u(t, x)), Dt(v(t, x)) ~ Dxx(v(t, x))]
    bcs = [
        u(0, x) ~ sin(2π * x), u(t, 0) ~ sin(-2π * t),
        v(0, x) ~ x * sin(2π), v(t, 0) ~ 0.0, v(t, 1) ~ u(t, 1),
    ]
    domains = [t ∈ Interval(0.0, 0.2), x ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(eqs, bcs, domains, [t, x], [u(t, x), v(t, x)])
    disc = MOLFiniteDifference([x => 0.05], t)

    sys, tspan = symbolic_discretize(pdesys, disc)
    # no continuous trace such as u(t, 1) or u(t, 1.0) is left in the equations
    @test !any(eq -> occursin(r"u\(t, [0-9.]+\)", string(eq)), equations(sys))

    prob = ODEProblem(mtkcompile(sys), nothing, tspan)
    sol = solve(prob, Tsit5(); saveat = 0.1, abstol = 1.0e-10, reltol = 1.0e-10)
    @test SciMLBase.successful_retcode(sol)
    @test sol[v(t, x)][end, end] ≈ sol[u(t, x)][end, end] atol = 1.0e-8
end

@testset "Corner points read by a mixed derivative" begin
    # No face covers a corner, and the centred stencil of u_xy at (2, 2) reads the corner
    # (1, 1), so the corner must hold the solution for the scheme to converge. The source
    # makes u = cos(πx) cos(πy) (1 + sin(t)/2) exact, with Neumann conditions; it is
    # ±1.42 at the corners at t = 1.
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    Dy = Differential(y)
    T = 1.0
    g(t) = 1 + sin(t) / 2
    uexact(x, y, t) = cos(π * x) * cos(π * y) * g(t)
    source(x, y, t, c) = cos(π * x) * cos(π * y) * cos(t) / 2 + 2π^2 * uexact(x, y, t) -
        c * π^2 * sin(π * x) * sin(π * y) * g(t)
    bcs = [
        u(0, x, y) ~ uexact(x, y, 0.0),
        Dx(u(t, 0.0, y)) ~ 0.0, Dx(u(t, 1.0, y)) ~ 0.0,
        Dy(u(t, x, 0.0)) ~ 0.0, Dy(u(t, x, 1.0)) ~ 0.0,
    ]
    domains = [t ∈ Interval(0.0, T), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    function corner_run(rhs, N)
        @named pdesys = PDESystem(
            [Dt(u(t, x, y)) ~ rhs], bcs, domains, [t, x, y], [u(t, x, y)]
        )
        disc = MOLFiniteDifference([x => 1 / (N - 1), y => 1 / (N - 1)], t)
        sys, tspan = symbolic_discretize(pdesys, disc)
        prob = ODEProblem(mtkcompile(sys), nothing, tspan)
        sol = solve(prob, Tsit5(); saveat = [0.0, T], abstol = 1.0e-10, reltol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)
        U, xs, ys = sol[u(t, x, y)][end, :, :], sol[x], sol[y]
        err = maximum(
            abs(U[i, j] - uexact(xs[i], ys[j], T))
                for i in 1:N, j in 1:N if !(i in (1, N) && j in (1, N))
        )
        return err, U[1, 1]
    end
    laplacian = Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y)))
    mixed = laplacian + Dx(Dy(u(t, x, y))) + source(x, y, t, 1)
    plain = laplacian + source(x, y, t, 0)

    # With u_xy: second order, and the corner holds the solution
    e17, c17 = corner_run(mixed, 17)
    e33, c33 = corner_run(mixed, 33)
    @test e17 < 0.1
    @test log2(e17 / e33) > 1.8
    @test c33 ≈ uexact(0.0, 0.0, T) atol = 3.0e-2

    # Without a mixed derivative the corners hold the solution too
    _, c0 = corner_run(plain, 17)
    @test c0 ≈ uexact(0.0, 0.0, T) atol = 3.0e-2

    # 3D: corners, edges and vertices keep their array form, so the number of equations
    # does not depend on the grid (1 interior, 6 faces, 12 edges, 8 vertices)
    @parameters z
    Dz = Differential(z)
    U3 = u(t, x, y, z)
    @named pdesys3 = PDESystem(
        [Dt(U3) ~ Dx(Dx(U3)) + Dy(Dy(U3)) + Dz(Dz(U3)) + Dx(Dy(U3))],
        [
            u(0, x, y, z) ~ 0.0,
            u(t, 0.0, y, z) ~ 0.0, u(t, 1.0, y, z) ~ 0.0, u(t, x, 0.0, z) ~ 0.0,
            u(t, x, 1.0, z) ~ 0.0, u(t, x, y, 0.0) ~ 0.0, u(t, x, y, 1.0) ~ 0.0,
        ],
        [
            t ∈ Interval(0.0, T), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0),
            z ∈ Interval(0.0, 1.0),
        ],
        [t, x, y, z], [U3]
    )
    for N in (9, 13)
        dx = 1 / (N - 1)
        disc3 = MOLFiniteDifference([x => dx, y => dx, z => dx], t)
        sys3, _ = symbolic_discretize(pdesys3, disc3)
        @test length(equations(sys3)) == 27
    end
end

@testset "Corner points hold the solution without a mixed derivative" begin
    @parameters t x y
    @variables u(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    U = u(t, x, y)
    T = 0.02
    domains = [t ∈ Interval(0.0, T), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    lin(t, x, y) = 1 + x + 2y
    perx(t, x, y) = exp(-4π^2 * t) * cos(2π * x) + y
    perxy(t, x, y) = exp(-8π^2 * t) * cos(2π * x) * cos(2π * y)
    dirichlet(f, v) = isequal(v, x) ?
        [u(t, 0, y) ~ f(t, 0, y), u(t, 1, y) ~ f(t, 1, y)] :
        [u(t, x, 0) ~ f(t, x, 0), u(t, x, 1) ~ f(t, x, 1)]
    neumann = [Dx(u(t, 0, y)) ~ 1.0, Dx(u(t, 1, y)) ~ 1.0, Dy(u(t, x, 0)) ~ 2.0, Dy(u(t, x, 1)) ~ 2.0]
    cases = [
        (lin, [dirichlet(lin, x); dirichlet(lin, y)], true),
        (lin, neumann, true),
        (lin, [dirichlet(lin, x); neumann[3:4]], true),
        (perx, [u(t, 0, y) ~ u(t, 1, y); dirichlet(perx, y)], false),
        (perxy, [u(t, 0, y) ~ u(t, 1, y), u(t, x, 0) ~ u(t, x, 1)], false),
    ]
    for (uexact, bcs, islinear) in cases
        @named pdesys = PDESystem(
            [Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U))], [u(0, x, y) ~ uexact(0, x, y); bcs],
            domains, [t, x, y], [U]
        )
        sys, tspan = symbolic_discretize(pdesys, MOLFiniteDifference([x => 1 / 16, y => 1 / 16], t))
        prob = ODEProblem(mtkcompile(sys), nothing, tspan)
        sol = solve(prob, Tsit5(); abstol = 1.0e-10, reltol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)
        S, xs, ys = sol[U][end, :, :], sol[x], sol[y]
        n = length(xs)
        E = [abs(S[i, j] - uexact(T, xs[i], ys[j])) for i in 1:n, j in 1:n]
        corner = [E[i, j] for i in (1, n), j in (1, n)]
        rest = maximum(E[i, j] for i in 1:n, j in 1:n if !(i in (1, n) && j in (1, n)))
        if islinear
            @test maximum(corner) < 1.0e-6
            @test sol(T, 0.01, 0.01; dv = U) ≈ uexact(T, 0.01, 0.01) atol = 1.0e-6
        else
            @test maximum(corner) <= rest + 1.0e-8
        end
    end
    uadv(t, x, y) = 1 + x + 2y - 2t
    uy(t, x, y) = 1 + 2y - t
    advcases = [
        (uadv, [dirichlet(uadv, x); dirichlet(uadv, y)]),
        (uadv, [dirichlet(uadv, x); neumann[3:4]]),
        (uy, [u(t, 0, y) ~ u(t, 1, y); dirichlet(uy, y)]),
        (uy, [u(t, 0, y) ~ u(t, 1, y); neumann[3:4]]),
    ]
    for (fadv, bcs) in advcases
        @named advsys = PDESystem(
            [Dt(U) ~ -Dx(U) - Dy(U) / 2 + (Dx(Dx(U)) + Dy(Dy(U))) / 10],
            [u(0, x, y) ~ fadv(0, x, y); bcs], domains, [t, x, y], [U]
        )
        disc = MOLFiniteDifference([x => 1 / 16, y => 1 / 16], t; advection_scheme = WENOScheme())
        sys, tspan = symbolic_discretize(advsys, disc)
        sol = solve(ODEProblem(mtkcompile(sys), nothing, tspan), Rodas4(); abstol = 1.0e-10, reltol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)
        S, xs, ys = sol[U][end, :, :], sol[x], sol[y]
        @test maximum(abs(S[i, j] - fadv(T, xs[i], ys[j])) for i in eachindex(xs), j in eachindex(ys)) < 1.0e-6
    end
    @named clash = PDESystem(
        [Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U))],
        [u(0, x, y) ~ 2.0, u(t, 0, y) ~ 1.0, u(t, 1, y) ~ 1.0, u(t, x, 0) ~ 3.0, u(t, x, 1) ~ 3.0],
        domains, [t, x, y], [U]
    )
    sys, tspan = symbolic_discretize(clash, MOLFiniteDifference([x => 1 / 8, y => 1 / 8], t))
    sol = solve(ODEProblem(mtkcompile(sys), nothing, tspan), Rodas4())
    @test SciMLBase.successful_retcode(sol)
    S = sol[U][end, :, :]
    @test all(S[i, j] ≈ 2.0 for i in (1, 9), j in (1, 9))
    for xbcs in ([u(t, 0, y)^3 ~ 1.0, u(t, 1, y)^3 ~ 1.0], [u(t, 0, y) ~ 1 / y, u(t, 1, y) ~ 1 / y])
        @named odd = PDESystem(
            [Dt(U) ~ Dx(Dx(U)) + Dy(Dy(U))],
            [u(0, x, y) ~ 1.0; xbcs; u(t, x, 0) ~ 1.0; u(t, x, 1) ~ 1.0], domains, [t, x, y], [U]
        )
        sys, tspan = symbolic_discretize(odd, MOLFiniteDifference([x => 1 / 8, y => 1 / 8], t))
        sol = solve(ODEProblem(mtkcompile(sys), nothing, tspan), Rodas4())
        @test SciMLBase.successful_retcode(sol)
        S = sol[U][end, :, :]
        @test all(S[i, j] ≈ 1.0 for i in (1, 9), j in (1, 9))
    end
    @parameters z
    Dz = Differential(z)
    U3 = u(t, x, y, z)
    dom3 = [t ∈ Interval(0.0, T), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0), z ∈ Interval(0.0, 1.0)]
    bcs3 = (
        [
            u(t, 0, y, z) ~ 1.0, u(t, 1, y, z) ~ 1.0, u(t, x, 0, z) ~ 1.0,
            u(t, x, 1, z) ~ 1.0, u(t, x, y, 0) ~ 1.0, u(t, x, y, 1) ~ 1.0,
        ],
        [u(t, 0, y, z) ~ u(t, 1, y, z), u(t, x, 0, z) ~ u(t, x, 1, z), u(t, x, y, 0) ~ u(t, x, y, 1)],
    )
    for bcs in bcs3
        @named sys3 = PDESystem(
            [Dt(U3) ~ Dx(Dx(U3)) + Dy(Dy(U3)) + Dz(Dz(U3))], [u(0, x, y, z) ~ 1.0; bcs],
            dom3, [t, x, y, z], [U3]
        )
        neqs = map((5, 9)) do n
            d, ts = symbolic_discretize(sys3, MOLFiniteDifference([x => 1 / (n - 1), y => 1 / (n - 1), z => 1 / (n - 1)], t))
            sol3 = solve(ODEProblem(mtkcompile(d), nothing, ts), Rodas4())
            @test SciMLBase.successful_retcode(sol3)
            @test all(v -> isapprox(v, 1.0; atol = 1.0e-8), sol3[U3][end, :, :, :])
            length(equations(d))
        end
        @test neqs[1] == neqs[2]
    end
end

bc_closure_allocations(f::F, II) where {F} = @allocated f(II)

@testset "Boundary value closures add no Hermite work to other schemes" begin
    PB = MethodOfLines.PDEBase
    function closures(pdesys, disc, xs)
        pb = PB.parsed_boundary_map(pdesys, disc)
        tsys = PB.transform_pde_system!(pb.v, pb.boundarymap, pb.pdesys, disc)
        s = PB.construct_discrete_space(pb.v, disc)
        ivs = PB.indvars(pb.v)
        orders = Dict(
            y => collect(union(PB.d_orders(y, getfield(tsys, :eqs)), PB.d_orders(y, getfield(tsys, :bcs))))
                for y in ivs
        )
        derivweights = PB.construct_differential_discretizer(tsys, s, disc, orders)
        _, bcmap = PB.split_ics_bcs(pb.boundarymap, pb.v, disc)
        indexmap = Dict(xs[i] => i for i in eachindex(xs))
        funcs = MethodOfLines.generate_boundary_val_funcs(s, [], bcmap, indexmap, derivweights)
        bs = mapreduce(byx -> mapreduce(y -> byx[y], vcat, s.x̄), vcat, values(bcmap))
        k = findfirst(b -> !(b isa MethodOfLines.InterfaceBoundary), bs)
        wall = bs[k]
        direct(II) = MethodOfLines.boundary_value_maps(II, s, wall, derivweights, indexmap)
        rule(II) = MethodOfLines.hermite_partner_derivative_rule(derivweights, s, wall.u, II, wall.x)
        return funcs[k], direct, rule
    end
    @parameters t x y
    @variables u(..)
    Dt, Dx, Dy = Differential(t), Differential(x), Differential(y)
    @named heat = PDESystem(
        Dt(u(t, x)) ~ Dx(Dx(u(t, x))), [u(0, x) ~ sin(π * x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0],
        [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)]
    )
    f, direct, rule = closures(heat, MOLFiniteDifference([x => 1 / 16], t), [x])
    II = CartesianIndex(2)
    @test isequal(f(II), direct(II))
    alloc(g) = minimum(bc_closure_allocations(g, II) for _ in 1:5)
    @test alloc(f) <= alloc(direct)
    @test rule(II) === nothing
    @test alloc(rule) == 0
    @named heat2 = PDESystem(
        Dt(u(t, x, y)) ~ Dx(Dx(u(t, x, y))) + Dy(Dy(u(t, x, y))),
        [
            u(0, x, y) ~ sin(π * x) * sin(π * y), u(t, 0, y) ~ 0.0, u(t, 1, y) ~ 0.0,
            u(t, x, 0) ~ 0.0, u(t, x, 1) ~ 0.0,
        ],
        [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)],
        [t, x, y], [u(t, x, y)]
    )
    hdisc = MOLFiniteDifference([x => 1 / 8, y => 1 / 8], t; advection_scheme = HermiteScheme())
    f2, direct2, _ = closures(heat2, hdisc, [x, y])
    @test length(f2(CartesianIndex(3, 3))) > length(direct2(CartesianIndex(3, 3)))
end

struct BoundaryProfile
    c::Float64
end
(p::BoundaryProfile)(x) = p.c * (1 + x)
boundary_profile(c) = BoundaryProfile(c)
@register_symbolic boundary_profile(c)::SymbolicUtils.FnType{Tuple{Real}, Real, Nothing}

@testset "boundary value inside a symbolic call operation" begin
    @parameters x
    @variables u(..) v(..)
    eqs = [u(x) ~ 1 + x, v(x) ~ boundary_profile(u(1.0))(x)]
    bcs = [u(0.0) ~ 1.0, u(1.0) ~ 2.0, v(0.0) ~ 2.0, v(1.0) ~ 4.0]
    @named pdesys = PDESystem(eqs, bcs, [x ∈ Interval(0.0, 1.0)], [x], [u(x), v(x)])
    prob = discretize(pdesys, MOLFiniteDifference([x => 0.1], nothing))
    sol = solve(prob, NewtonRaphson(); abstol = 1.0e-12)
    @test successful_retcode(sol)
    # u(1) = 2, so v = 2(1 + x)
    @test sol[v(x)] ≈ 2 .* (1 .+ sol[x])
end

@testset "Commutative slice broadcasts preserve operands in a fixed order" begin
    @variables A[1:8, 1:8] B[1:8, 1:8] C[1:8, 1:8] v[1:8] w[1:8]
    a, b = A[1:4, 4:7], A[4:7, 4:7]
    c, d = A[1:4, 1:4], A[4:7, 1:4]
    stencil = (
        broadcast(*, -729.0, a), broadcast(*, 729.0, b),
        broadcast(*, -2187.0, c), broadcast(*, 2187.0, d),
    )
    finalize(expr) = MethodOfLines.array_noinline_broadcasts(Symbolics.unwrap(expr))
    for (f, ops) in (
            (+, stencil), (+, (a, b, a)), (+, (0.0, 1.0, 2.0, a, b)),
            (+, (1.0, a)), (*, (v, w, v)), (*, (A, B, C)),
            (*, (A[:, 1:1], B[1:1, :])), (+, (A, B[:, 1:1], C[1:1, :])),
        )
        expr = Symbolics.unwrap(broadcast(f, ops...))
        canonical = finalize(expr)
        @test isequal(canonical, finalize(broadcast(f, reverse(ops)...)))
        @test isequal(canonical, finalize(broadcast(f, Base.tail(ops)..., first(ops))))
        input = map(finalize, SymbolicUtils.arguments(expr))
        output = SymbolicUtils.arguments(canonical)
        @test length(output) == length(input)
        @test all(arg -> count(isequal(arg), input) == count(isequal(arg), output), input)
        @test size(canonical) == size(expr)
    end
    @test !isequal(finalize(broadcast(-, a, b)), finalize(broadcast(-, b, a)))
end

@testset "Dense stencil weights compare without rendering" begin
    cache = IdDict{SymbolicUtils.BasicSymbolic, Vector{SymbolicUtils.BasicSymbolic}}()
    short_a, short_b = [1.0, 2.0], [0.0, 2.0]
    long_a = collect(2.0:4097)
    long_b = copy(long_a)
    long_b[1] = 10.0
    for (a, b) in ((short_a, short_b), (long_a, long_b))
        MethodOfLines.compare_broadcast_operands(a, b, cache)
    end
    short_alloc = @allocated MethodOfLines.compare_broadcast_operands(short_a, short_b, cache)
    long_alloc = @allocated MethodOfLines.compare_broadcast_operands(long_a, long_b, cache)
    @test long_alloc < short_alloc + 1024
    @test MethodOfLines.compare_broadcast_operands(long_a, long_b, cache) < 0
    @test MethodOfLines.compare_broadcast_operands(long_b, long_a, cache) > 0
    @test MethodOfLines.compare_broadcast_operands(long_a, copy(long_a), cache) == 0

    matrix_a = reshape(collect(2.0:17), 4, 4)
    matrix_b = copy(matrix_a)
    matrix_b[1] = 10.0
    @test MethodOfLines.compare_broadcast_operands(matrix_a, matrix_b, cache) < 0
    @test MethodOfLines.compare_broadcast_operands(matrix_b, matrix_a, cache) > 0

    @variables u[1:2]
    left = broadcast(*, [1.0, 2.0], u[1:2])
    right = broadcast(*, [0.0, 2.0], u[1:2])
    expr = Symbolics.unwrap(broadcast(+, left, right))
    canonical = MethodOfLines.array_noinline_broadcasts(expr)
    reversed = MethodOfLines.array_noinline_broadcasts(Symbolics.unwrap(broadcast(+, right, left)))
    @test isequal(canonical, reversed)
    input = map(
        x -> MethodOfLines.array_noinline_broadcasts(Symbolics.unwrap(x)),
        SymbolicUtils.arguments(expr)
    )
    output = SymbolicUtils.arguments(canonical)
    @test length(output) == length(input)
    @test all(arg -> count(isequal(arg), input) == count(isequal(arg), output), input)
end

function discretized_third_derivative_eqs(rhs)
    @parameters t x y
    @variables u(..)
    Dt = Differential(t)
    U = u(t, x, y)
    bcs = [u(0, x, y) ~ sinpi(x) * sinpi(y), u(t, 0, y) ~ 0.0, u(t, x, 1) ~ 0.0]
    domains = [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0), y ∈ Interval(0.0, 1.0)]
    @named pdesys = PDESystem(Dt(U) ~ rhs, bcs, domains, [t, x, y], [U])
    n = 10
    disc = MOLFiniteDifference([x => 1 / (n - 1), y => 1 / (n - 1)], t; approx_order = 2)
    sys, _ = symbolic_discretize(pdesys, disc)
    return get_eqs(sys)
end

@testset "2D third-derivative discretization keeps a fixed summand order" begin
    @parameters t x y
    @variables u(..)
    Dx, Dy = Differential(x), Differential(y)
    U = u(t, x, y)
    rhs_a = (Dx^2)(U) + (Dy^2)(U) + (Dx^3)(U) + (Dy^3)(U)
    rhs_b = (Dy^3)(U) + (Dx^3)(U) + (Dy^2)(U) + (Dx^2)(U)

    eqs = discretized_third_derivative_eqs(rhs_a)
    @test length(eqs) > 0
    for _ in 1:4
        @test isequal(discretized_third_derivative_eqs(rhs_a), eqs)
    end
    @test isequal(discretized_third_derivative_eqs(rhs_b), eqs)
end
