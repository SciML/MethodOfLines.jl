using SciMLTesting, MethodOfLines, Test
using JET

run_qa(
    MethodOfLines;
    explicit_imports = true,
    reexports_allow = (:discretize, :symbolic_discretize),
    aqua_kwargs = (; persistent_tasks = (; tmax = 300)),
    ei_kwargs = (;
        all_explicit_imports_are_public = (;
            # These are PDEBase/Symbolics developer hooks required to implement the
            # discretizer extension points; their owners have not declared them public.
            ignore = (
                :error_analysis, :get_ops, :insert, :remove, :sym_dot,
                :symbolic_to_float, :unitindex, :unitindices, :update_varmap!, :vcat!,
            ),
        ),
        all_qualified_accesses_are_public = (;
            # These are required by the Base/PDEBase/SciMLBase/SymbolicUtils
            # developer interfaces; their owners do not declare them public,
            # and they are not user-facing API.
            ignore = (
                :AbstractCartesianIndex, :EquationState, :PDESolution,
                :cardinalize_eqs!, :observed, :parse_bcs, :scalarization_function,
                :promote_symtype, # public since SymbolicUtils 4.46; older supported releases lack the metadata
                # SymbolicUtils/ModelingToolkitBase code generation, for the staggered
                # groups' in-place `update!`, which `generate_rhs` has no option to build
                :ArrayMaker, :build_function_wrapper, :eval_or_rgf, :flat_unknowns,
                :reorder_parameters,
                # the Julia manual documents extending it for custom broadcasts
                :broadcasted,
                # the element type `copy` gives a broadcast, without evaluating it
                :combine_eltypes,
            ),
        ),
    ),
)
