# abstract type AbstractRule{T} end

# abstract type ConditionalRule{T} <: AbstractRule{T} end
# struct SimpleRule{T} <: AbstractReplacementRule{T}
#     r::T
#     priority::Int
# end

# struct UpwindRule{T, T2}
#     r::T
#     priority::Int
#     condition::T2
# end
# struct RuleSet{T, T2}
#     derivrules::T
#     valrules::T2
# end

# function RuleSet(rules::Vector{T}, conditional_rules::Vector{C}) where {T<:SimpleRule, C<:ConditionalRule}
#     priorities = vcat(map(r -> r.priority, rules), map(r -> r.priority, conditional_rules))

#     for (i,r) in enumerate(vcat(rules, conditional_rules))

#     end

# ModelingToolkit.substitute(expr, rule::AbstractRule{T}) where T = substitute(expr, rule.r)

"""
`generate_finite_difference_rules`

Generate a vector of finite difference rules to dictate what to replace variables in the `pde` with at the gridpoint `II`.

Care is taken to make sure that the rules only use points that are actually in the discretized grid by progressively up/downwinding the stencils when the gridpoint `II` is close to the boundary.

There is a general catch all ruleset that uses the cartesian centered difference scheme for derivatives, and simply the discretized variable at the given gridpoint for particular variables.

There are of course more specific schemes that are used to improve stability/speed/accuracy when particular forms are encountered in the PDE. These rules are applied first to override the general ruleset.

##Currently implemented special cases are as follows:
    - Spherical derivatives
    - Nonlinear laplacian uses a half offset centered scheme for the inner derivative to improve stability
    - Spherical nonlinear laplacian.
    - Upwind schemes to be used for odd ordered derivatives multiplied by a coefficient, downwinding when the coefficient is positive, and upwinding when the coefficient is negative.

Please submit an issue if you know of any special cases which impact stability or accuracy that are not implemented, with links to papers and/or code that demonstrates the special case.
"""
function generate_finite_difference_rules(
        II::CartesianIndex, s::DiscreteSpace, depvars, pde::Equation,
        derivweights::DifferentialDiscretizer, bmap, indexmap;
        contains_integral = has_integral(pde),
        contains_running_integral = contains_integral && has_integral(pde, is_running_integral)
    )
    terms = split_terms(pde, s.x̄)
    if length(II) != 0
        # Whole-domain integrals may drop rank; stencil generators and running
        # (dummy-upper-bound) integrals cannot — those need every IV in `indexmap`.
        stencilvars = idx_depvars(depvars, s, indexmap)
        # Standard cartesian centered difference scheme
        central_deriv_rules_cartesian = if derivweights.advection_scheme isa HermiteScheme
            generate_hermite_rules(
                II, s, stencilvars, derivweights, bmap, indexmap, terms
            )
        else
            generate_cartesian_rules(
                II, s, stencilvars, derivweights, bmap, indexmap, terms
            )
        end
        # Mixed derivative rules, a tensor-product stencil for every ordered pair of
        # directions, so only built when the equation can match one
        mixed_deriv_rules_cartesian = has_mixed_derivative(pde, s) ?
            generate_mixed_rules(
                II, s, stencilvars, derivweights, bmap, indexmap, terms
            ) : []
        # Advection rules
        if derivweights.advection_scheme isa UpwindScheme
            advection_rules = generate_winding_rules(
                II, s, stencilvars, derivweights, bmap, indexmap, terms
            )
        elseif derivweights.advection_scheme isa FunctionalScheme
            advection_rules = generate_advection_rules(
                derivweights.advection_scheme, II, s,
                stencilvars, derivweights, bmap, indexmap, terms
            )
            advection_rules = vcat(
                advection_rules,
                generate_winding_rules(
                    II, s, stencilvars, derivweights, bmap,
                    indexmap, terms; skip = [1]
                )
            )
        elseif derivweights.advection_scheme isa HermiteScheme
            advection_rules = []
        else
            error("Unsupported advection scheme $(derivweights.advection_scheme) encountered.")
        end

        # Nonlinear laplacian scheme
        nonlinlap_rules = generate_nonlinlap_rules(
            II, s, stencilvars, derivweights, bmap, indexmap, terms
        )

        # Spherical diffusion scheme
        spherical_diffusion_rules = generate_spherical_diffusion_rules(
            II, s, stencilvars, derivweights, bmap, indexmap, split_additive_terms(pde)
        )
        # The running-integral rules cost O(index) symbolic terms each, so building them at
        # every point is quadratic in the grid size.
        integration_rules = contains_running_integral ?
            vec(generate_euler_integration_rules(II, s, stencilvars, indexmap, terms)) : []
    else
        central_deriv_rules_cartesian = []
        advection_rules = []
        nonlinlap_rules = []
        spherical_diffusion_rules = []
        mixed_deriv_rules_cartesian = []
        integration_rules = []
    end

    cb_rules = generate_cb_rules(II, s, depvars, derivweights, bmap, indexmap, terms)

    contains_integral && (
        integration_rules = vcat(
            integration_rules,
            vec(generate_whole_domain_integration_rules(II, s, depvars, indexmap, terms))
        )
    )
    return vcat(
        cb_rules, vec(spherical_diffusion_rules), vec(nonlinlap_rules),
        vec(mixed_deriv_rules_cartesian), vec(central_deriv_rules_cartesian),
        vec(advection_rules), integration_rules
    )
end

function generate_finite_difference_rules(
        II::CartesianIndex, s::DiscreteSpace{W, M, G}, depvars,
        pde::Equation, derivweights::DifferentialDiscretizer,
        bmap, indexmap; contains_integral = has_integral(pde), contains_running_integral = false
    ) where {W, M, G <: StaggeredGrid}
    terms = split_terms(pde, s.x̄)
    if length(II) != 0
        stencilvars = idx_depvars(depvars, s, indexmap)
        # Standard cartesian centered difference scheme
        central_deriv_rules_cartesian = generate_cartesian_rules(
            II, s, stencilvars, derivweights, bmap, indexmap, terms
        )
    else
        central_deriv_rules_cartesian = []
    end
    advection_rules = []
    nonlinlap_rules = []
    spherical_diffusion_rules = []
    integration_rules = []

    contains_integral && (
        integration_rules = vcat(
            integration_rules,
            vec(generate_whole_domain_integration_rules(II, s, depvars, indexmap, terms))
        )
    )
    return vcat(
        vec(spherical_diffusion_rules), vec(nonlinlap_rules),
        vec(central_deriv_rules_cartesian), vec(advection_rules), integration_rules
    )
end
