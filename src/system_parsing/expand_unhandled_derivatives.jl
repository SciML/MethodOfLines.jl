"""
    expand_unhandled_spatial_derivatives!(v, boundarymap, pdesys, disc)

Rewrite spatial derivatives that the finite-difference schemes cannot match, such as
`Dx(c * Dy(u))` or `Dx(x * u)`, into expanded form. Nested derivatives of a dependent
variable, nonlinear Laplacians, and spherical Laplacians are left unchanged so their
dedicated stencils still apply.

This is the fallback of `PDEBase.transform_pde_system!` when the full transformation is
skipped: periodic interfaces, or `should_transform = false`. Without the rewrite,
substitution replaces the inner derivative and the independent variables, and
`expand_derivatives` then turns the outer derivative into zero.

`v`, `boundarymap` and `pdesys` are the normalized variable map, parsed boundary map and
system. The rewritten wall conditions replace their entries in `boundarymap`.
"""
function expand_unhandled_spatial_derivatives!(
        v::PDEBase.VariableMap, boundarymap, pdesys::PDESystem, disc::MOLFiniteDifference
    )
    disc.advection_scheme isa HermiteScheme && return pdesys
    depvar_ops = v.depvar_ops
    xs = v.x̄
    eqs = map(eq -> _rewrite_equation(eq, depvar_ops, xs), get_eqs(pdesys))
    bcs = copy(get_bcs(pdesys))
    for byx in values(boundarymap), list in values(byx), k in eachindex(list)
        b = list[k]
        b isa Union{LowerBoundary, UpperBoundary} || continue
        eq = _rewrite_equation(b.eq, depvar_ops, xs)
        isequal(eq, b.eq) && continue
        i = findfirst(isequal(b.eq), bcs)
        i === nothing || (bcs[i] = eq)
        list[k] = b isa UpperBoundary ? UpperBoundary(b.u, v.time, b.x, b.order, eq, v) :
            LowerBoundary(b.u, v.time, b.x, b.order, eq, v)
    end
    return PDESystem(
        eqs, bcs, pdesys.domain, pdesys.ivs, get_dvs(pdesys), pdesys.ps;
        name = pdesys.name, initial_conditions = pdesys.initial_conditions
    )
end

function _rewrite_equation(eq::Equation, depvar_ops, xs)
    return _rewrite_unhandled_derivatives(eq.lhs, depvar_ops, xs) ~
        _rewrite_unhandled_derivatives(eq.rhs, depvar_ops, xs)
end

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
