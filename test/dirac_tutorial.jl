using OrdinaryDiffEq, SciMLBase, Test

function dirac_tutorial_models()
    tutorial = joinpath(@__DIR__, "..", "docs", "src", "tutorials", "schroedinger.md")
    # Run the tutorial's PDE and discretization setup without loading Plots.
    setup_match = match(
        r"(?ms)^```@example dirac\n.*?(^@parameters t, x\n.*?^prob = discretize\(sys, disc\))$",
        replace(read(tutorial, String), "\r\n" => "\n")
    )
    isnothing(setup_match) && error("Could not find the Dirac @example setup in $tutorial")
    setup = setup_match.captures[1]

    return map((26, 51)) do points
        model = Module(:DiracTutorial)
        include_string(
            model,
            "using MethodOfLines, DomainSets, ModelingToolkit\n" *
                replace(setup, r"\bx => \d+\b" => "x => $points"),
            tutorial
        )
        return points, model
    end
end

# Load the example before the testset so its bindings are visible to the solve.
models = dirac_tutorial_models()

@testset "Periodic free Dirac mode" begin
    k = 2π
    ω = hypot(k, 1.0)
    exact_u1(t, x) = cos(k * x) * cos(ω * t)
    exact_u2(t, x) = (k * sin(k * x) - cos(k * x)) * sin(ω * t) / ω

    errors = map(models) do (points, model)
        # The periodic fixture starts with the same nonzero u1 at both ends.
        @test model.u1_0(model.xmin) == model.u1_0(model.xmax) == 1.0
        @test model.u2_0(model.xmin) == model.u2_0(model.xmax) == 0.0

        prob = remake(model.prob; tspan = (0.0, 0.1))
        sol = solve(prob; saveat = 0.025, abstol = 1.0e-10, reltol = 1.0e-10)
        @test SciMLBase.successful_retcode(sol)

        times, xs = sol[model.t], sol[model.x]
        u1 = sol[model.u1(model.t, model.x)]
        u2 = sol[model.u2(model.t, model.x)]
        @test times[end] ≈ 0.1
        @test length(xs) == points
        @test xs ≈ range(0, 1; length = points)
        @test u1[:, 1] ≈ u1[:, end] atol = 1.0e-9
        @test u2[:, 1] ≈ u2[:, end] atol = 1.0e-9

        # Trapezoidal weights count the shared periodic endpoint only once.
        density = abs2.(u1) .+ abs2.(u2)
        dx = xs[2] - xs[1]
        norm_squared = dx .* (
            vec(sum(density; dims = 2)) .- (density[:, 1] .+ density[:, end]) ./ 2
        )
        @test maximum(abs.(norm_squared .- 0.5)) < 1.0e-7

        return (
            maximum(abs.(u1 .- [exact_u1(t, x) for t in times, x in xs])),
            maximum(abs.(u2 .- [exact_u2(t, x) for t in times, x in xs])),
        )
    end

    coarse, fine = errors
    for (coarse_error, fine_error) in zip(coarse, fine)
        @test fine_error < 2.5e-3
        @test fine_error < 0.3 * coarse_error
    end
end
