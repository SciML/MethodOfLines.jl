"""
    expand_unhandled_spatial_derivatives(pdesys, disc)

Rewrite spatial derivatives that the finite-difference schemes cannot match, such as
`Dx(c * Dy(u))` or `Dx(x * u)`, into expanded form. Nested derivatives of a dependent
variable, nonlinear Laplacians, and spherical Laplacians are left unchanged so their
dedicated stencils still apply.

This is needed when [`should_transform`](@ref) is skipped: periodic interfaces, or
`should_transform = false`. Without the rewrite, substitution replaces the inner
derivative and the independent variables, and `expand_derivatives` then turns the
outer derivative into zero. When the transformation does run, the original system
is left unchanged so that path can still expand or introduce auxiliary variables.
"""
function expand_unhandled_spatial_derivatives(pdesys::PDESystem, disc::MOLFiniteDifference)
    disc.advection_scheme isa HermiteScheme && return pdesys
    depvar_ops = get_ops(get_dvs(pdesys))
    _transformation_skipped(pdesys, disc, depvar_ops) || return pdesys
    xs = _spatial_ivs(pdesys, disc)
    eqs = _map_equations(get_eqs(pdesys)) do eq
        _rewrite_equation(eq, depvar_ops, xs)
    end
    bcs = _map_equations(get_bcs(pdesys)) do eq
        _rewrite_equation(eq, depvar_ops, xs)
    end
    return PDESystem(
        eqs, bcs, pdesys.domain, pdesys.ivs, get_dvs(pdesys), pdesys.ps;
        name = pdesys.name, initial_conditions = pdesys.initial_conditions
    )
end

# Match `should_transform` without parsing boundary maps: that parse runs later,
# after `lower_boundaries`, and unlowered Rectangle traces are not valid input yet.
# Periodic and other interface conditions put a dependent variable on both sides.
function _transformation_skipped(pdesys, disc::MOLFiniteDifference, depvar_ops)
    disc.should_transform || return true
    return _has_interface_bc(get_bcs(pdesys), depvar_ops)
end

_has_interface_bc(bc::Equation, depvar_ops) =
    !isempty(get_depvars(bc.lhs, depvar_ops)) && !isempty(get_depvars(bc.rhs, depvar_ops))
_has_interface_bc(bcs::AbstractArray, depvar_ops) =
    any(bc -> _has_interface_bc(bc, depvar_ops), bcs)
_has_interface_bc(bc, depvar_ops) = false

function _spatial_ivs(pdesys, disc)
    ivs = collect(get_ivs(pdesys))
    t = disc.time
    t === nothing && return ivs
    return filter(x -> !isequal(safe_unwrap(x), safe_unwrap(t)), ivs)
end

_map_equations(f, eqs::Equation) = f(eqs)
_map_equations(f, eqs::AbstractArray) = map(eq -> _map_equations(f, eq), eqs)
_map_equations(f, eqs) = f(eqs)

function _rewrite_equation(eq::Equation, depvar_ops, xs)
    return _rewrite_unhandled_derivatives(eq.lhs, depvar_ops, xs) ~
        _rewrite_unhandled_derivatives(eq.rhs, depvar_ops, xs)
end
_rewrite_equation(eq, depvar_ops, xs) = eq

function _isequal_any(x, xs)
    xu = safe_unwrap(x)
    return any(y -> isequal(xu, safe_unwrap(y)), xs)
end

# Whether `ex` is a nested spatial derivative of a dependent variable.
function _depvar_derivative_chain(ex, depvar_ops, xs)
    e = safe_unwrap(ex)
    seen = false
    while iscall(e) && operation(e) isa Differential
        op = operation(e)
        _isequal_any(op.x, xs) || return false
        seen = true
        e = safe_unwrap(only(arguments(e)))
    end
    seen || return false
    iscall(e) || return false
    return any(isequal(operation(e)), depvar_ops)
end

function _rebuild_call(ex, newargs)
    oldargs = arguments(ex)
    length(oldargs) == length(newargs) && all(map(===, oldargs, newargs)) && return ex
    return TermInterface.maketerm(
        typeof(ex), operation(ex), newargs, TermInterface.metadata(ex)
    )
end

function _rewrite_unhandled_derivatives(ex, depvar_ops, xs)
    exu = safe_unwrap(ex)
    iscall(exu) || return exu
    op = operation(exu)
    newargs = map(a -> _rewrite_unhandled_derivatives(a, depvar_ops, xs), arguments(exu))
    rebuilt = _rebuild_call(exu, collect(newargs))
    if op isa Differential && _isequal_any(op.x, xs)
        _depvar_derivative_chain(rebuilt, depvar_ops, xs) && return rebuilt
        nonlinlap_check(only(arguments(rebuilt)), op) !== nothing && return rebuilt
        expanded = safe_unwrap(expand_derivatives(rebuilt))
        if isequal(expanded, rebuilt)
            throw(
                ArgumentError(
                    lazy"The derivative $(Num(rebuilt)) could not be discretized. Write the expression in expanded form, or register the derivative of any symbolic coefficient."
                )
            )
        end
        return _rewrite_unhandled_derivatives(expanded, depvar_ops, xs)
    end
    return rebuilt
end
