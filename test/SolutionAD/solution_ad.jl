using ModelingToolkit, MethodOfLines, DomainSets, OrdinaryDiffEq, SciMLSensitivity, Test
using DifferentiationInterface: DifferentiationInterface, AutoMooncake, AutoZygote
using ForwardDiff: ForwardDiff
using Mooncake: Mooncake
using NonlinearSolve: NewtonRaphson
using SymbolicIndexingInterface: setp_oop
using Zygote: Zygote

# Reverse-mode gradients through `solve` and the solution interface, against ForwardDiff.
@parameters t x α β
@variables u(..) v(..) w(..) z(..)
Dt = Differential(t)
Dx = Differential(x)
Dxx = Differential(x)^2
domains = [t ∈ Interval(0.0, 1.0), x ∈ Interval(0.0, 1.0)]
disc = MOLFiniteDifference([x => 0.1], t)
# The symbols are built once, outside the differentiated functions, as constants for Mooncake.
const U = u(t, x)
const V = u(x, t)
const Φ = v(t, x)
const W = w(x)
const Z = z(x)
p0 = [1.2, 2.1]
tol = (abstol = 1.0e-8, reltol = 1.0e-8)

backends = ("Mooncake" => AutoMooncake(), "Zygote" => AutoZygote())

function test_gradient(loss, ps; rtol = 1.0e-4)
    g_forward = ForwardDiff.gradient(loss, ps)
    @testset "$name" for (name, backend) in backends
        @test DifferentiationInterface.gradient(loss, backend, ps) ≈ g_forward rtol = rtol
    end
    return nothing
end

function solver(prob)
    set_p = setp_oop(prob, [α, β])
    return (ps; kwargs...) -> solve(
        remake(prob; p = set_p(prob, ps)); saveat = 0.1, tol..., kwargs...
    )
end

heat_system(bcs, U = U) = PDESystem(
    Dt(U) ~ (α + β) * Dxx(U), bcs, domains, [t, x], [U], [α => 1.2, β => 2.1]; name = :heat
)
compile(sys, disc = disc) = ODEProblem(mtkcompile(symbolic_discretize(sys, disc)[1]), nothing)
heat = heat_system([u(0, x) ~ cos(x), u(t, 0) ~ exp(-t), u(t, 1) ~ exp(-t) * cos(1)])

@testset "$path" for (path, prob) in (
        ("DAE path", discretize(heat, disc)), ("compiled ODE path", compile(heat)),
    )
    solve_at = solver(prob)
    data = solve_at(p0)[U]
    test_gradient(ps -> sum(abs2, solve_at(ps)[U] .- 0.5 .* data), p0)
    test_gradient(p0) do ps
        sol = solve_at(ps; sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)))
        return sum(abs2, sol[U] .- 0.5 .* data)
    end
    test_gradient(ps -> sum(solve_at(ps)[U][end, :]), p0)
    test_gradient(ps -> sum(solve_at(ps)[U, 2:4, :]), p0)
    # A repeated index counts twice.
    test_gradient(ps -> sum(abs2, solve_at(ps)[U, [2, 2], :]), p0)
    # Every variable, interpolated on the grid in space.
    test_gradient(ps -> sum(sum, solve_at(ps)(0.53, :)), p0)
    # Indexing and interpolation of one solution object in the same loss.
    test_gradient(p0) do ps
        sol = solve_at(ps)
        return sum(abs2, sol[U]) + sol(0.53, 0.37; dv = U)
    end
    # The grid has no dependence on the solution.
    @test Zygote.gradient(ps -> sum(solve_at(ps)[x]), p0)[1] === nothing
end

@testset "observed boundary points" begin
    # On the compiled path the boundary points are observed: the Neumann one through the states
    # next to it, and the other one through α directly, not through the states.
    solve_at = solver(
        compile(
            heat_system([u(0, x) ~ cos(x), Dx(u(t, 0)) ~ 0.0, u(t, 1) ~ α * exp(-t) * cos(1)])
        )
    )
    test_gradient(ps -> sum(abs2, solve_at(ps)[U]), p0)
    test_gradient(p0) do ps
        sol = solve_at(ps; sensealg = InterpolatingAdjoint(autojacvec = ReverseDiffVJP(true)))
        return sum(abs2, sol[U])
    end
    # A homogeneous boundary is observed as an integer constant.
    solve_at = solver(compile(heat_system([u(0, x) ~ sinpi(x), u(t, 0) ~ 0.0, u(t, 1) ~ 0.0])))
    test_gradient(ps -> sum(abs2, solve_at(ps)[U]), p0)
end

@testset "interpolation at points" begin
    solve_at = solver(discretize(heat, disc))
    test_gradient(ps -> solve_at(ps)(0.53, 0.37; dv = U), p0)
    test_gradient(ps -> sum(solve_at(ps)(0.53, 0.05:0.1:0.95; dv = U)), p0)
    # Saved at one time only.
    test_gradient(ps -> solve_at(ps; saveat = [1.0])(1.0, 0.37; dv = U), p0)
    # The coordinates of an evaluation have gradients too, the slopes of the interpolation.
    sol = solve_at(p0)
    test_gradient(ξ -> sol(ξ[1], ξ[2]; dv = U), [0.53, 0.37]; rtol = 1.0e-8)
    test_gradient(ξs -> sum(abs2, sol(0.53, ξs; dv = U)), [0.37, 0.61]; rtol = 1.0e-8)
    test_gradient(ξ -> sum(sum, sol(0.53, ξ[1])), [0.37]; rtol = 1.0e-8)
    test_gradient(q -> solve_at(q[1:2])(q[3], q[4]; dv = U), [p0; 0.53; 0.37])
end

@testset "time as the last argument" begin
    # The field is stored with time last, and the arguments of `sol(x, t; dv)` follow it.
    solve_at = solver(
        discretize(
            heat_system([u(x, 0) ~ cos(x), u(0, t) ~ exp(-t), u(1, t) ~ exp(-t) * cos(1)], V),
            disc
        )
    )
    test_gradient(ps -> sum(abs2, solve_at(ps)[V]), p0)
    test_gradient(ps -> solve_at(ps)(0.37, 0.53; dv = V), p0)
    test_gradient(ps -> sum(solve_at(ps)(:, 0.53; dv = V)), p0)
    sol = solve_at(p0)
    test_gradient(ξ -> sol(ξ[1], 0.53; dv = V), [0.37]; rtol = 1.0e-8)
    # Without `dv` the arguments follow `sol.ivs`, time first.
    test_gradient(ξ -> sum(sum, sol(0.53, ξ[1])), [0.37]; rtol = 1.0e-8)
end

@testset "staggered grid" begin
    # The points of `v` lie half a step off the grid, and the interpolation extends its first
    # cell to the edge of the domain, where this loss reads it.
    wave = PDESystem(
        [Dt(U) ~ -α * Dx(Φ), Dt(Φ) ~ -Dx(U) - β * Φ],
        [u(0, x) ~ sinpi(2x), v(0, x) ~ 0.0, u(t, 1) ~ u(t, 0), v(t, 0) ~ v(t, 1)],
        domains, [t, x], [U, Φ], [α => 1.2, β => 2.1]; name = :wave
    )
    staggered = MOLFiniteDifference(
        [x => 0.1], t; grid_align = MethodOfLines.StaggeredGrid(), edge_aligned_var = Φ
    )
    solve_at = solver(compile(wave, staggered))
    test_gradient(q -> sum(solve_at(q[1:2])(q[3], q[4])), [p0; 0.53; 0.02])
end

@testset "complex-valued field" begin
    # A complex-valued variable is reconstructed from its real and imaginary parts, which the
    # rules do not cover: an error, not a zero gradient. The same for a typed one.
    @parameters V0
    @variables ψ(..) ϕ(..)::Complex
    ψ0 = ((1 + im) / sqrt(2)) * sinpi(2x)
    systems = (
        PDESystem(
            [im * Dt(ψ(t, x)) ~ Dxx(ψ(t, x)) + V0 * ψ(t, x)],
            [ψ(0, x) => ψ0, ψ(t, 0) ~ 0, ψ(t, 1) ~ 0], domains, [t, x], [ψ(t, x)],
            [V0 => 0.5]; name = :inferred
        ) => ψ(t, x),
        PDESystem(
            [im * Dt(ϕ(t, x)) ~ Dxx(ϕ(t, x)) + V0 * ϕ(t, x)],
            [ϕ(0, x) => ψ0, ϕ(t, 0) ~ 0, ϕ(t, 1) ~ 0], domains, [t, x], [ϕ(t, x)],
            [V0 => 0.5]; name = :typed
        ) => ϕ(t, x),
    )
    for (sys, Ψ) in systems
        prob = discretize(sys, MOLFiniteDifference([x => 20], t))
        set_V = setp_oop(prob, [V0])
        solve_V(ps) = solve(remake(prob; p = set_V(prob, ps)); saveat = 0.1)
        energy(ps) = sum(abs2, solve_V(ps)[Ψ])
        @test_throws "differentiation of the solution is not implemented" Zygote.gradient(energy, [0.5])
        point(ps) = abs2(solve_V(ps)(0.53, 0.37; dv = Ψ))
        @test_throws "differentiation of the solution is not implemented" Zygote.gradient(point, [0.5])
    end
end

@testset "stationary" begin
    # The solver's solution is a `NonlinearSolution`. The parameter in the boundary condition
    # makes the eliminated boundary point an observed one that depends on it. `z` is eliminated
    # at all 41 points, which go through two observed functions.
    poisson = PDESystem(
        [Dxx(W) ~ -α * sinpi(x) + β * W, Z ~ α * W^2 + x], [w(0) ~ 0.0, w(1) ~ β],
        [x ∈ Interval(0.0, 1.0)], [x], [W, Z], [α => 1.2, β => 2.1]; name = :poisson
    )
    prob = discretize(poisson, MOLFiniteDifference([x => 0.025], nothing))
    set_p = setp_oop(prob, [α, β])
    solve_at(ps) = solve(
        remake(prob; p = set_p(prob, ps)), NewtonRaphson(); abstol = 1.0e-12, reltol = 1.0e-12
    )
    test_gradient(ps -> sum(abs2, solve_at(ps)[W]), p0; rtol = 1.0e-6)
    test_gradient(ps -> solve_at(ps)[W, 41], p0; rtol = 1.0e-6)
    test_gradient(ps -> sum(abs2, solve_at(ps)[Z]), p0; rtol = 1.0e-6)
    test_gradient(ps -> solve_at(ps)(0.37; dv = W), p0; rtol = 1.0e-6)
end
