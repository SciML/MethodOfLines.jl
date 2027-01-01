using DomainSets: Interval
using MethodOfLines
using ModelingToolkit
using OrdinaryDiffEqRosenbrock: Rodas4P
using SciMLBase: successful_retcode
using Test

include(joinpath(@__DIR__, "..", "shared", "ode_discretize.jl"))

@parameters t x
@variables u(..)
Dt = Differential(t)
Dx = Differential(x)

exact(t, x) = x^2 + 0.2t
eq = Dt(u(t, x)) ~ -Dx(u(t, x)) + 0.1 * (Dx^2)(u(t, x)) + 2x
bcs = [u(0, x) ~ exact(0, x), u(t, 0) ~ exact(t, 0), u(t, 1) ~ exact(t, 1)]
t_end = 0.1
domains = [t ∈ Interval(0.0, t_end), x ∈ Interval(0.0, 1.0)]
@named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

centered(v, p, t, x, dx) = (v[5] - v[3]) / (2dx)
scheme = FunctionalScheme{7, 7}(centered, fill(nothing, 3), fill(nothing, 3), false)
disc = MOLFiniteDifference([x => 1 / 7], t; advection_scheme = scheme)
sol = solve(ode_discretize(pdesys, disc), Rodas4P(); abstol = 1.0e-10, reltol = 1.0e-10)

@test successful_retcode(sol)
@test maximum(abs, sol[u(t, x)][end, :] .- exact.(t_end, sol[x])) < 1.0e-8
