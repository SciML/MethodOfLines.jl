using DomainSets: Interval
using MethodOfLines
using ModelingToolkit
using OrdinaryDiffEqLowOrderRK: Euler
using SciMLBase: ODEProblem, solve, successful_retcode

@parameters t x
@variables u(..)
Dt = Differential(t)
Dx = Differential(x)

velocity = 1.0
dx = 1 / 16
dt = dx / (2 * abs(velocity))
tmax = 4dt
exact(t, x) = sinpi(2 * (x - velocity * t))

eq = Dt(u(t, x)) ~ -velocity * Dx(u(t, x))
bcs = [u(0, x) ~ exact(0, x), u(t, 0) ~ exact(t, 0), u(t, 1) ~ exact(t, 1)]
domains = [t ∈ Interval(0.0, tmax), x ∈ Interval(0.0, 1.0)]
@named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])

disc = MOLFiniteDifference([x => dx], t; advection_scheme = PPMScheme(abs(velocity) * dt))
sys, tspan = symbolic_discretize(pdesys, disc)
prob = ODEProblem(mtkcompile(sys), nothing, tspan)
sol = solve(prob, Euler(); dt, adaptive = false)

@assert successful_retcode(sol)
@assert length(sol.t) == 5 && sol.t[end] == tmax
