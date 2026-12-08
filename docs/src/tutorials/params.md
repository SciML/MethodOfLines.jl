# Adding parameters

We can also build up more complicated systems with multiple dependent variables and parameters as follows

```@example ivs1
using ModelingToolkit, MethodOfLines, OrdinaryDiffEq, DomainSets

@parameters t x
@parameters Dn=0.5 Dp=2.0
@variables u(..) v(..)
Dt = Differential(t)
Dx = Differential(x)
Dxx = Differential(x)^2

eqs = [Dt(u(t, x)) ~ Dn * Dxx(u(t, x)) + u(t, x) * v(t, x),
    Dt(v(t, x)) ~ Dp * Dxx(v(t, x)) - u(t, x) * v(t, x)]
bcs = [u(0, x) ~ sin(pi * x / 2),
    v(0, x) ~ sin(pi * x / 2),
    u(t, 0) ~ 0.0, Dx(u(t, 1)) ~ 0.0,
    v(t, 0) ~ 0.0, Dx(v(t, 1)) ~ 0.0]

domains = [t ∈ Interval(0.0, 1.0),
    x ∈ Interval(0.0, 1.0)]

@named pdesys = PDESystem(
    eqs, bcs, domains, [t, x], [u(t, x), v(t, x)], [Dn, Dp])

discretization = MOLFiniteDifference([x => 0.1], t)

prob = discretize(pdesys, discretization) # This gives a DAEProblem since it's time-dependent

sol = solve(prob)

discrete_x = sol[x]
discrete_t = sol[t]

solu = sol[u(t, x)]
solv = sol[v(t, x)]

using Plots

anim = @animate for i in 1:length(discrete_t)
    p1 = plot(discrete_x, solu[i, :], label = "u, t=$(discrete_t[i])";
        legend = false, xlabel = "x", ylabel = "u", ylim = [0, 1])
    p2 = plot(discrete_x, solv[i, :], label = "v, t=$(discrete_t[i])";
        legend = false, xlabel = "x", ylabel = "v", ylim = [0, 1])
    plot(p1, p2)
end
gif(anim, "plot.gif", fps = 30)
```

## Remake with different parameter values

The system does not need to be re-discretized every time we want to plot with different parameters, the system can be remade with new parameters with `remake`. See the `ModelingToolkit.jl` [docs](https://docs.sciml.ai/ModelingToolkit/stable/tutorials/ode_modeling/#Algebraic-relations-and-structural-simplification) for more ways to manipulate a `prob` post discretization.

```@example ivs2
using ModelingToolkit, MethodOfLines, OrdinaryDiffEq, DomainSets

@parameters t x
@parameters Dn=0.5 Dp=2.0
@variables u(..) v(..)
Dt = Differential(t)
Dx = Differential(x)
Dxx = Differential(x)^2

eqs = [Dt(u(t, x)) ~ Dn * Dxx(u(t, x)) + u(t, x) * v(t, x),
    Dt(v(t, x)) ~ Dp * Dxx(v(t, x)) - u(t, x) * v(t, x)]
bcs = [u(0, x) ~ sin(pi * x / 2),
    v(0, x) ~ sin(pi * x / 2),
    u(t, 0) ~ 0.0, Dx(u(t, 1)) ~ 0.0,
    v(t, 0) ~ 0.0, Dx(v(t, 1)) ~ 0.0]

domains = [t ∈ Interval(0.0, 1.0),
    x ∈ Interval(0.0, 1.0)]

@named pdesys = PDESystem(
    eqs, bcs, domains, [t, x], [u(t, x), v(t, x)], [Dn, Dp])

discretization = MOLFiniteDifference([x => 0.1], t)

prob = discretize(pdesys, discretization) # This gives a DAEProblem since it's time-dependent

sols = []
for (Dnval, Dpval) in zip(rand(10), rand(10))
    newprob = remake(prob, p = [Dn => Dnval, Dp => Dpval])
    push!(sols, solve(newprob))
end

using Plots
for (j, sol) in enumerate(sols)
    discrete_x = sol[x]
    discrete_t = sol[t]
    solu = sol[u(t, x)]
    solv = sol[v(t, x)]
    anim = @animate for i in 1:length(discrete_t)
        p1 = plot(discrete_x, solu[i, :], label = "u, t=$(discrete_t[i])";
            legend = false, xlabel = "x", ylabel = "u", ylim = [0, 1])
        p2 = plot(discrete_x, solv[i, :], label = "v, t=$(discrete_t[i])";
            legend = false, xlabel = "x", ylabel = "v", ylim = [0, 1])
        plot(p1, p2)
    end
    gif(anim, "plot_$j.gif", fps = 10)
end
```

## Scan parameter sets in parallel

For larger parameter scans, use an [ensemble problem](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/).
The callback selects the current trajectory's parameter set with `ctx.sim_id`.
Pass symbolic pairs to `remake` so the values follow `Dn` and `Dp` even if
discretization changes their storage order. `EnsembleThreads()` uses the Julia
threads available to run the solves. Passing `nothing` selects the default
solver for the discretized problem.

```@example ivs2
using SciMLBase: EnsembleThreads

parameter_sets = [(0.25, 1.0), (1.0, 0.5)]

function prob_func(prob, ctx)
    Dnval, Dpval = parameter_sets[ctx.sim_id]
    return remake(prob; p = [Dn => Dnval, Dp => Dpval])
end

ensemble_prob = EnsembleProblem(prob; prob_func)
ensemble_sol = solve(
    ensemble_prob, nothing, EnsembleThreads(); trajectories = length(parameter_sets)
)
length(ensemble_sol.u)
```
