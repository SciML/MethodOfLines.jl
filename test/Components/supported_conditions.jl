using MethodOfLines, ModelingToolkit, DomainSets, OrdinaryDiffEq, Test
import PDEBase

@parameters t x
dx = 0.1

@testset "supported_conditions declarations" begin
    fd = PDEBase.supported_conditions(MOLFiniteDifference([x => dx], t))
    ps = PDEBase.supported_conditions(PseudospectralDiscretization([x => 8], t))
    for sc in (fd, ps)
        @test sc isa PDEBase.SupportedConditions
        @test !isempty(sc)
        @test sc.dirichlet === true
        @test sc.neumann === true
        @test sc.robin === true
        @test sc.periodic === true
        @test sc.time_dependent === true
        @test :interval in sc.geometries
        @test :box in sc.geometries
    end
    @test fd.interface === true
    @test ps.interface === false
    @test occursin("periodic value condition", ps.notes)

    for sc in (fd, ps)
        markdown = sprint(show, MIME"text/markdown"(), sc)
        @test occursin("| Condition | Supported |", markdown)
        @test occursin("| Dirichlet | yes |", markdown)
        @test occursin("| Neumann | yes |", markdown)
    end
    @test occursin("| Interface | yes |", sprint(show, MIME"text/markdown"(), fd))
    @test occursin("| Interface | no |", sprint(show, MIME"text/markdown"(), ps))
end

@testset "declared support matches behaviour" begin
    @variables u(..)
    Dt = Differential(t)
    Dx = Differential(x)
    # u_t = u_xx - 1 has the exact solution 1 + t + x + x^2, which both spatial schemes
    # differentiate exactly, so wrong boundary data cannot pass.
    eq = Dt(u(t, x)) ~ Dx(Dx(u(t, x))) - 1
    tend = 0.1
    domains = [t ∈ Interval(0.0, tend), x ∈ Interval(0.0, 1.0)]
    exact(t, x) = 1 + t + x + x^2
    # Time-dependent Dirichlet on the left, then Neumann and Robin on the right
    for bcs in (
            [u(0, x) ~ exact(0, x), u(t, 0) ~ 1 + t, Dx(u(t, 1)) ~ 3],
            [u(0, x) ~ exact(0, x), u(t, 0) ~ 1 + t, Dx(u(t, 1)) + u(t, 1) ~ 6 + t],
        )
        @named pdesys = PDESystem(eq, bcs, domains, [t, x], [u(t, x)])
        for disc in (
                MOLFiniteDifference([x => dx], t),
                PseudospectralDiscretization([x => 8], t),
                MOLFiniteDifference([x => dx], t; advection_scheme = HermiteScheme()),
            )
            sol = solve(discretize(pdesys, disc); reltol = 1.0e-10, abstol = 1.0e-10)
            @test SciMLBase.successful_retcode(sol)
            @test maximum(abs.(sol[u(t, x)][end, :] .- exact.(tend, sol[x]))) < 1.0e-8
        end
    end
end

@testset "HermiteScheme declares its own support" begin
    hermite(spec...) = MOLFiniteDifference([spec...], t; advection_scheme = HermiteScheme())
    sc = PDEBase.supported_conditions(hermite(x => dx))
    @test sc.interface === false
    @test sc.periodic === true

    @parameters x1 x2
    @variables u(..) u1(..) u2(..)
    Dt = Differential(t)
    D1 = Differential(x1)
    D2 = Differential(x2)
    domains = [t ∈ Interval(0.0, 0.1), x1 ∈ Interval(0.0, 0.5), x2 ∈ Interval(0.5, 1.0)]
    @named two_domains = PDESystem(
        [Dt(u1(t, x1)) ~ -D1(u1(t, x1)), Dt(u2(t, x2)) ~ -D2(u2(t, x2))],
        [
            u1(0, x1) ~ x1, u2(0, x2) ~ x2, u1(t, 0) ~ -t, u1(t, 0.5) ~ u2(t, 0.5),
            D2(u2(t, 1)) ~ 1,
        ],
        domains, [t, x1, x2], [u1(t, x1), u2(t, x2)]
    )
    @test_throws ArgumentError discretize(two_domains, hermite(x1 => 0.05, x2 => 0.05))

    Dx = Differential(x)
    @named periodic = PDESystem(
        Dt(u(t, x)) ~ Dx(Dx(u(t, x))), [u(0, x) ~ sin(2π * x), u(t, 0) ~ u(t, 1)],
        [t ∈ Interval(0.0, 0.1), x ∈ Interval(0.0, 1.0)], [t, x], [u(t, x)]
    )
    for spec in (dx, 11)
        sol = solve(discretize(periodic, hermite(x => spec)))
        @test SciMLBase.successful_retcode(sol)
    end
    @test_throws ArgumentError discretize(periodic, hermite(x => collect(0.0:dx:1.0)))
end

@testset "documentation tables render" begin
    # Evaluate the `@eval` blocks of the docs page itself, each in its own module
    docs = read(joinpath(@__DIR__, "..", "..", "docs", "src", "boundary_conditions.md"), String)
    eval_blocks(page) = [m.captures[1] for m in eachmatch(r"```@eval\r?\n(.*?)```"s, page)]
    blocks = eval_blocks(docs)
    # a checkout with CRLF line endings finds the same blocks
    @test length(eval_blocks(replace(docs, r"\r?\n" => "\r\n"))) == 2
    # Value cell of the row whose first cell is exactly `Interface`
    function interface_status(block)
        md = Base.include_string(Module(), block)
        html = sprint(show, MIME"text/html"(), md)
        row = r"<tr><td[^>]*>Interface</td><td[^>]*>((?:(?!</td>).)*)</td></tr>"s
        return only(eachmatch(row, html))[1]
    end
    fd_blocks = filter(b -> occursin("MOLFiniteDifference(", b), blocks)
    ps_blocks = filter(b -> occursin("PseudospectralDiscretization(", b), blocks)
    @test length(blocks) == 2
    @test length(fd_blocks) == 1
    @test length(ps_blocks) == 1
    @test interface_status(only(fd_blocks)) == "yes"
    @test interface_status(only(ps_blocks)) == "no"

    # Malformed statuses that merely contain the expected word must not pass
    fixture(status) = """
    import Markdown
    Markdown.parse("| Condition | Supported |\\n| --- | --- |\\n| Interface | $status |")
    """
    @test interface_status(fixture("yesterday")) != "yes"
    @test interface_status(fixture("unknown")) != "no"
end
