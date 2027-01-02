using SafeTestsets
using SciMLTesting

const FUNCTIONAL_GROUPS = [
    "Components",
    "Complex",
    "Complex_Indexing",
    "Brusselator",
    "Diffusion_NU",
    "Nonlinlap_ADV",
    "Sol_Interface",
    "MOL_Interface2",
    "Diffusion",
    "Integrals",
    "Convection_WENO",
    "Higher_Order",
    "Stationary",
    "Mixed_Derivatives",
    "DAE",
    "Nonlinear_Diffusion",
    "Nonlinear_Diffusion_NU",
    "MOL_Interface1",
    "2D_Diffusion",
    "Burgers",
    "Convection",
    "Convection_NU",
    "Wave_Eq_Staggered",
    "Discretization",
    "Connectors",
    "Pseudospectral",
]

run_tests(;
    core = () -> nothing,
    groups = Dict(
        "Components" => function ()
            @safetestset "Tangential derivatives in boundary conditions" begin
                include(joinpath(@__DIR__, "Components", "tangential_bc_errors.jl"))
            end
            @safetestset "MOLFiniteDifference Utils" begin
                include(joinpath(@__DIR__, "Components", "utils_test.jl"))
            end
            @safetestset "Discretization of space and grid types" begin
                include(joinpath(@__DIR__, "Components", "DiscreteSpace.jl"))
            end
            @safetestset "Nonlinear laplacian IV interpolation order" begin
                include(joinpath(@__DIR__, "Components", "nonlinear_laplacian_ivs.jl"))
            end
            @safetestset "Variable PDE mapping and interior construction" begin
                include(joinpath(@__DIR__, "Components", "interiormap_test.jl"))
            end
            @safetestset "Fornberg" begin
                include(joinpath(@__DIR__, "Components", "MOLfornberg_weights.jl"))
            end
            @safetestset "WENO dispatch" begin
                include(joinpath(@__DIR__, "Components", "weno_dispatch.jl"))
            end
            @safetestset "WENO Non-Uniform Core" begin
                include(joinpath(@__DIR__, "Components", "weno_nonuniform_core.jl"))
            end
            @safetestset "WENO Non-Uniform Boundary" begin
                include(joinpath(@__DIR__, "Components", "weno_nonuniform_boundary.jl"))
            end
            @safetestset "WENO Boundary Integration" begin
                include(joinpath(@__DIR__, "Components", "weno_boundary_integration.jl"))
            end
            @safetestset "WENO Interface Coordinates" begin
                include(joinpath(@__DIR__, "Components", "weno_interface_coords.jl"))
            end
            @safetestset "WENO Stationary System" begin
                include(joinpath(@__DIR__, "Components", "weno_stationary.jl"))
            end
            @safetestset "ODEFunction" begin
                include(joinpath(@__DIR__, "Components", "ODEFunction_test.jl"))
            end
            @safetestset "MOLFiniteDifference Interface: Staggered constructors" begin
                include(joinpath(@__DIR__, "Components", "staggered_constructors.jl"))
            end
            @safetestset "MTK Metadata" begin
                include(joinpath(@__DIR__, "Components", "metadata.jl"))
            end
            @safetestset "Missing dependent variable" begin
                include(joinpath(@__DIR__, "Components", "missing_dependent_variable.jl"))
            end
            @safetestset "Undiscretized derivative error" begin
                include(joinpath(@__DIR__, "Components", "undiscretized_derivative.jl"))
            end
            @safetestset "Divergence-form mixed derivatives" begin
                include(joinpath(@__DIR__, "Components", "divergence_form_derivatives.jl"))
            end
            @safetestset "Spatial derivative of an expression" begin
                include(joinpath(@__DIR__, "Components", "derivative_of_expression.jl"))
            end
            @safetestset "Zero-extent BC extrapolation on small grids" begin
                include(joinpath(@__DIR__, "Components", "bc_extrap_zero_extent.jl"))
            end
            @safetestset "Functional scheme boundary extrapolation" begin
                include(joinpath(@__DIR__, "Components", "functional_scheme_boundary_extrapolation.jl"))
            end
            @safetestset "Box discretization supertype" begin
                include(joinpath(@__DIR__, "Components", "box_discretization_supertype.jl"))
            end
            @safetestset "PointPort node selection" begin
                include(joinpath(@__DIR__, "Components", "point_ports.jl"))
            end
            @safetestset "Parameters in initial conditions" begin
                include(joinpath(@__DIR__, "Components", "parameter_initial_conditions.jl"))
            end
            return @safetestset "Discrete Callbacks" begin
                include(joinpath(@__DIR__, "Components", "callbacks.jl"))
            end
        end,
        "Complex" => function ()
            @safetestset "Schroedinger" begin
                include(joinpath(@__DIR__, "Complex", "schroedinger.jl"))
            end
            return @safetestset "Free Dirac tutorial" begin
                include(joinpath(@__DIR__, "dirac_tutorial.jl"))
            end
        end,
        "Complex_Indexing" => function ()
            @safetestset "Complex-typed cubic NLS plane wave" begin
                include(joinpath(@__DIR__, "Complex", "typed_nls.jl"))
            end
            @safetestset "Complex-typed stationary solution indexing" begin
                include(joinpath(@__DIR__, "Complex", "typed_stationary_indexing.jl"))
            end
            return @safetestset "Inferred-complex solution indexing" begin
                include(joinpath(@__DIR__, "Complex", "inferred_complex_indexing.jl"))
            end
        end,
        "Brusselator" => joinpath(@__DIR__, "Brusselator", "brusselator_eq.jl"),
        "Diffusion_NU" => joinpath(@__DIR__, "Diffusion_NU", "MOL_1D_Linear_Diffusion_NonUniform.jl"),
        "Nonlinlap_ADV" => joinpath(@__DIR__, "Nonlinlap_ADV", "nonlinear_laplacian_advanced.jl"),
        "Sol_Interface" => joinpath(@__DIR__, "Sol_Interface", "solution_interface.jl"),
        "MOL_Interface2" => joinpath(@__DIR__, "MOL_Interface2", "MOLtest2.jl"),
        "Diffusion" => joinpath(@__DIR__, "Diffusion", "MOL_1D_Linear_Diffusion.jl"),
        "Integrals" => joinpath(@__DIR__, "Integrals", "MOL_1D_Integration.jl"),
        "Convection_WENO" => function ()
            @safetestset "1D Linear Convection WENO" begin
                include(joinpath(@__DIR__, "Convection_WENO", "MOL_1D_Linear_Convection_WENO.jl"))
            end
            @safetestset "WENO Pipeline Spatial Convergence (MMS)" begin
                include(joinpath(@__DIR__, "Convection_WENO", "MOL_1D_WENO_NU_Convergence.jl"))
            end
            return @safetestset "WENO Non-Uniform Interface/Periodic" begin
                include(joinpath(@__DIR__, "Convection_WENO", "MOL_1D_WENO_NU_Interface.jl"))
            end
        end,
        "Higher_Order" => joinpath(@__DIR__, "Higher_Order", "MOL_1D_HigherOrder.jl"),
        "Stationary" => joinpath(@__DIR__, "Stationary", "MOL_NonlinearProblem.jl"),
        "Mixed_Derivatives" => joinpath(@__DIR__, "Mixed_Derivatives", "MOL_Mixed_Deriv.jl"),
        "DAE" => joinpath(@__DIR__, "DAE", "MOL_1D_PDAE.jl"),
        "Nonlinear_Diffusion" => joinpath(@__DIR__, "Nonlinear_Diffusion", "MOL_1D_NonLinear_Diffusion.jl"),
        "Nonlinear_Diffusion_NU" => joinpath(@__DIR__, "Nonlinear_Diffusion_NU", "MOL_1D_NonLinear_Diffusion_NonUniform.jl"),
        "MOL_Interface1" => joinpath(@__DIR__, "MOL_Interface1", "MOLtest1.jl"),
        "2D_Diffusion" => joinpath(@__DIR__, "2D_Diffusion", "MOL_2D_Diffusion.jl"),
        "Burgers" => joinpath(@__DIR__, "Burgers", "burgers_eq.jl"),
        "Convection" => joinpath(@__DIR__, "Convection", "MOL_1D_Linear_Convection.jl"),
        "Convection_NU" => function ()
            @safetestset "Linear Convection, NonUniform" begin
                include(joinpath(@__DIR__, "Convection_NU", "MOL_1D_Linear_Convection_NonUniform.jl"))
            end
            return @safetestset "Linear Convection, Upwind Non-Uniform Interfaces" begin
                include(joinpath(@__DIR__, "Convection_NU", "MOL_1D_Interface_Upwind_NonUniform.jl"))
            end
        end,
        "Wave_Eq_Staggered" => function ()
            @safetestset "Staggered grids" begin
                include(joinpath(@__DIR__, "Wave_Eq_Staggered", "wave_eq_staggered.jl"))
            end
            return @safetestset "Staggered groups" begin
                include(joinpath(@__DIR__, "Wave_Eq_Staggered", "staggered_groups.jl"))
            end
        end,
        "Pseudospectral" => function ()
            @safetestset "Pseudospectral discretization" begin
                include(joinpath(@__DIR__, "Pseudospectral", "pseudospectral.jl"))
            end
            return @safetestset "Pseudospectral FFT extension and 3D" begin
                include(joinpath(@__DIR__, "Pseudospectral", "fft.jl"))
            end
        end,
        "Discretization" => function ()
            @safetestset "Equation discretization" begin
                include(joinpath(@__DIR__, "Discretization", "equation_discretization.jl"))
            end
            @safetestset "Hermite finite differences" begin
                include(joinpath(@__DIR__, "Discretization", "hermite.jl"))
            end
            return @safetestset "Problem construction" begin
                include(joinpath(@__DIR__, "Discretization", "problem_construction.jl"))
            end
        end,
        "Connectors" => joinpath(@__DIR__, "Connectors", "point_ports_heat.jl"),
        # Own environment: ModelingToolkitNeuralNets pulls in Lux. Not part of "All".
        "NeuralNets" => (;
            env = joinpath(@__DIR__, "NeuralNets"),
            body = joinpath(@__DIR__, "NeuralNets", "neural_network_terms.jl"),
        ),
        # Own environment: needs CUDA and a GPU. Not part of "All" and not listed in
        # test_groups.toml, so CI never runs it; run locally with GROUP=GPU.
        "GPU" => (;
            env = joinpath(@__DIR__, "GPU"),
            body = joinpath(@__DIR__, "GPU", "solution_wrap.jl"),
        ),
    ),
    qa = (; env = joinpath(@__DIR__, "qa"), body = joinpath(@__DIR__, "qa", "qa.jl")),
    all = FUNCTIONAL_GROUPS,
)
