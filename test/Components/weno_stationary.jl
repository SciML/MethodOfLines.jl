using Test
using MethodOfLines, ModelingToolkit, DomainSets
using SciMLBase: NonlinearProblem

# Regression test for #789: WENOScheme on a time-independent system used to
# throw `MethodError: no method matching Num(::Nothing)`.
@parameters x
@variables u(..)
Dx = Differential(x)

@named pdesys = PDESystem(
    Dx(Dx(u(x))) - Dx(u(x)) ~ 0, [u(0) ~ 0.0, u(1) ~ 1.0],
    [x ∈ Interval(0.0, 1.0)], [x], [u(x)]
)

@testset "WENO stationary system, uniform grid" begin
    disc = MOLFiniteDifference([x => 0.1]; advection_scheme = WENOScheme())
    prob = discretize(pdesys, disc)
    @test prob isa NonlinearProblem
end

@testset "WENO stationary system, nonuniform grid" begin
    xs = collect(range(0.0, 1.0; length = 21)) .^ 1.2
    disc = MOLFiniteDifference([x => xs]; advection_scheme = WENOScheme())
    prob = discretize(pdesys, disc)
    @test prob isa NonlinearProblem
end
