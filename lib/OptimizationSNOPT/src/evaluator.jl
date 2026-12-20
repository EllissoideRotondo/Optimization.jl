"""
    SnoptEvaluator(cache::OptimizationCache)

Solver-specific state built inside `__solve`: the constraint Jacobian buffer `J`,
the problem sizes and the evaluation counters. The SNOPT callbacks close over this
object.
"""
mutable struct SnoptEvaluator{C <: OptimizationCache, JT}
    const cache::C
    const J::JT
    const n::Int
    const num_cons::Int
    f_calls::Int
    f_grad_calls::Int
end

function SnoptEvaluator(cache::OptimizationCache)
    f = cache.f
    T = eltype(cache.u0)
    n = length(cache.u0)
    num_cons = cache.ucons === nothing ? 0 : length(cache.ucons)

    J = if isnothing(f.cons_jac_prototype)
        zeros(T, num_cons, n)
    else
        similar(f.cons_jac_prototype, T)
    end

    return SnoptEvaluator(cache, J, n, num_cons, 0, 0)
end

# Pass the current `cache.p`, which `reinit!` may replace, to the instantiated
# derivative functions; without it they keep the parameters from `init`. As in
# OptimizationIpopt, the `AutoSymbolics` wrappers hold the parameters themselves, and
# `instantiate_function` turns `nothing` into `NullParameters()`, so those cases are
# called without `p`.
function accepts_live_p(evaluator::SnoptEvaluator)
    adtype = evaluator.cache.f.adtype
    return !(
        adtype isa ADTypes.AutoSymbolics ||
            (adtype isa ADTypes.AutoSparse && adtype.dense_ad isa ADTypes.AutoSymbolics) ||
            evaluator.cache.p === nothing ||
            evaluator.cache.p isa SciMLBase.NullParameters
    )
end

# SNOPT minimizes, so a `MaxSense` objective and its gradient change sign.
function eval_objective(evaluator::SnoptEvaluator, x)
    l = evaluator.cache.f(x, evaluator.cache.p)
    evaluator.f_calls += 1
    return evaluator.cache.sense === OptimizationBase.MaxSense ? -l : l
end

function eval_constraint(evaluator::SnoptEvaluator, g, x)
    if accepts_live_p(evaluator)
        evaluator.cache.f.cons(g, x, evaluator.cache.p)
    else
        evaluator.cache.f.cons(g, x)
    end
    return
end

function eval_objective_gradient(evaluator::SnoptEvaluator, G, x)
    if evaluator.cache.f.grad === nothing
        error(
            "Use OptimizationFunction to pass the objective gradient or " *
                "automatically generate it with one of the autodiff backends. " *
                "If you are using the ModelingToolkit symbolic interface, pass the `grad` kwarg set to `true` in `OptimizationProblem`."
        )
    end
    if accepts_live_p(evaluator)
        evaluator.cache.f.grad(G, x, evaluator.cache.p)
    else
        evaluator.cache.f.grad(G, x)
    end
    evaluator.f_grad_calls += 1

    if evaluator.cache.sense === OptimizationBase.MaxSense
        G .*= -one(eltype(G))
    end

    return
end

# The combined functions take `nothing` for a quantity that SNOPT does not request.
function eval_objective_and_gradient(evaluator::SnoptEvaluator, G, x)
    G === nothing && return eval_objective(evaluator, x)
    cache = evaluator.cache
    fg = cache.f.fg
    if fg === nothing
        eval_objective_gradient(evaluator, G, x)
        return eval_objective(evaluator, x)
    end
    l = accepts_live_p(evaluator) ? fg(G, x, cache.p) : fg(G, x)
    evaluator.f_calls += 1
    evaluator.f_grad_calls += 1
    cache.sense === OptimizationBase.MaxSense || return l
    G .*= -one(eltype(G))
    return -l
end

function eval_constraint_and_jacobian(evaluator::SnoptEvaluator, c, j, x)
    c === nothing || eval_constraint(evaluator, c, x)
    j === nothing || eval_constraint_jacobian(evaluator, j, x)
    return
end

# Writes the Jacobian values into `j` in the order SNOPT stores them: the nonzeros of
# the sparse matrix in CSC order, or the dense matrix in column-major order.
function eval_constraint_jacobian(evaluator::SnoptEvaluator, j, x)
    if isempty(j)
        return
    elseif evaluator.cache.f.cons_j === nothing
        error(
            "Use OptimizationFunction to pass the constraints' jacobian or " *
                "automatically generate it with one of the autodiff backends. " *
                "If you are using the ModelingToolkit symbolic interface, pass the `cons_j` kwarg set to `true` in `OptimizationProblem`."
        )
    end
    J = evaluator.J
    cons_j = evaluator.cache.f.cons_j
    p = evaluator.cache.p
    # Sparse instantiation can capture `p` in a two-argument `cons_j` wrapper.
    if accepts_live_p(evaluator) && applicable(cons_j, J, x, p)
        cons_j(J, x, p)
    else
        cons_j(J, x)
    end
    if J isa SparseMatrixCSC
        nnz = nonzeros(J)
        length(j) == length(nnz) ||
            throw(
            DimensionMismatch(
                "SNOPT requested $(length(j)) Jacobian nonzeros, but the cached sparse Jacobian has $(length(nnz))"
            )
        )
        for (i, Ji) in zip(eachindex(j), nnz)
            j[i] = Ji
        end
    else
        j .= vec(J)
    end
    return
end
