using OptimizationBase, OptimizationSNOPT
using OptimizationSNOPT: SnoptEvaluator, eval_constraint, eval_constraint_jacobian,
    eval_constraint_and_jacobian, eval_objective, eval_objective_and_gradient,
    eval_objective_gradient
using SparseArrays: SparseMatrixCSC, nnz
using Test
using ADTypes, ForwardDiff

# The evaluator supplies the values that SNOPT requests. These tests call it directly,
# so they run without the SNOPT library.
#
# objective  f(x, p) = p1 * x1^2 + x2^2         gradient [2 p1 x1, 2 x2]
# constraint c(x, p) = [p2 * x1 - x2, x1 * x2]  Jacobian [p2 -1; x2 x1]
evaluator_objective(x, p) = p[1] * x[1]^2 + x[2]^2
function evaluator_constraint(res, x, p)
    res[1] = p[2] * x[1] - x[2]
    res[2] = x[1] * x[2]
    return
end
function evaluator_gradient(G, x, p)
    G[1] = 2 * p[1] * x[1]
    G[2] = 2 * x[2]
    return
end
function evaluator_jacobian(J, x, p)
    J[1, 1] = p[2]
    J[1, 2] = -1
    J[2, 1] = x[2]
    J[2, 2] = x[1]
    return
end

function evaluator_values(cache, x)
    evaluator = SnoptEvaluator(cache)
    G = zeros(2)
    c = zeros(2)
    j = zeros(evaluator.J isa SparseMatrixCSC ? nnz(evaluator.J) : 4)
    objective = eval_objective(evaluator, x)
    eval_objective_gradient(evaluator, G, x)
    eval_constraint(evaluator, c, x)
    eval_constraint_jacobian(evaluator, j, x)
    # The combined functions that SNOPT calls, on an evaluator of their own so that
    # the counters above belong to the separate functions.
    combined = SnoptEvaluator(cache)
    combined_G = zeros(2)
    combined_c = zeros(2)
    combined_j = zero(j)
    combined_objective = eval_objective_and_gradient(combined, combined_G, x)
    eval_constraint_and_jacobian(combined, combined_c, combined_j, x)
    @test combined_objective ≈ objective
    @test combined_G ≈ G
    @test combined_c ≈ c
    @test combined_j ≈ j
    @test (combined.f_calls, combined.f_grad_calls) == (1, 1)
    # Values alone: the derivative arguments are `nothing`.
    @test eval_objective_and_gradient(combined, nothing, x) ≈ objective
    @test (combined.f_calls, combined.f_grad_calls) == (2, 1)
    return (; evaluator, objective, G, c, j)
end

@testset "Evaluator values follow the parameters of reinit!: $label" for (label, optf) in (
        (
            "dense AD",
            OptimizationFunction(
                evaluator_objective, AutoForwardDiff(); cons = evaluator_constraint
            ),
        ),
        (
            "sparse AD",
            OptimizationFunction(
                evaluator_objective, AutoSparse(AutoForwardDiff());
                cons = evaluator_constraint
            ),
        ),
        (
            "user derivatives",
            OptimizationFunction(
                evaluator_objective; cons = evaluator_constraint,
                grad = evaluator_gradient, cons_j = evaluator_jacobian
            ),
        ),
    )
    prob = OptimizationProblem(
        optf, [0.5, 0.5], [1.0, 3.0]; lcons = zeros(2), ucons = zeros(2)
    )
    cache = init(prob, SnoptOptimizer())
    x = [2.0, 5.0]

    # Both Jacobian layouts are column-major, and every entry is structurally nonzero.
    first_values = evaluator_values(cache, x)
    @test first_values.objective ≈ 29.0
    @test first_values.G ≈ [4.0, 10.0]
    @test first_values.c ≈ [1.0, 10.0]
    @test first_values.j ≈ [3.0, 5.0, -1.0, 2.0]
    @test first_values.evaluator.f_calls == 1
    @test first_values.evaluator.f_grad_calls == 1

    # Regression: the gradient, constraints and constraint Jacobian kept the
    # parameters of `init` after `reinit!(cache; p)`.
    reinit!(cache; p = [10.0, -4.0])
    second_values = evaluator_values(cache, x)
    @test second_values.objective ≈ 65.0
    @test second_values.G ≈ [40.0, 10.0]
    @test second_values.c ≈ [-13.0, 10.0]
    @test second_values.j ≈ [-4.0, 5.0, -1.0, 2.0]
    # Each evaluator starts its counters at zero.
    @test second_values.evaluator.f_calls == 1
end

@testset "Sparse Jacobian values follow the CSC order of the prototype" begin
    # c(x) = [x1, x1 + 2 x3, 3 x2] has the Jacobian [1 0 0; 1 0 2; 0 3 0], whose
    # nonzeros in CSC order are [1, 1, 3, 2].
    function banded_constraint(res, x, _)
        res[1] = x[1]
        res[2] = x[1] + 2 * x[3]
        res[3] = 3 * x[2]
        return
    end
    optf = OptimizationFunction(
        (x, _) -> sum(abs2, x), AutoSparse(AutoForwardDiff()); cons = banded_constraint
    )
    prob = OptimizationProblem(optf, ones(3); lcons = zeros(3), ucons = zeros(3))
    evaluator = SnoptEvaluator(init(prob, SnoptOptimizer()))
    @test nnz(evaluator.J) == 4
    j = zeros(4)
    eval_constraint_jacobian(evaluator, j, ones(3))
    @test j == [1.0, 1.0, 3.0, 2.0]
    @test_throws DimensionMismatch eval_constraint_jacobian(evaluator, zeros(9), ones(3))
end

@testset "MaxSense changes the sign of the objective and its gradient" begin
    optf = OptimizationFunction(evaluator_objective, AutoForwardDiff())
    prob = OptimizationProblem(
        optf, [0.5, 0.5], [1.0, 3.0]; sense = OptimizationBase.MaxSense
    )
    evaluator = SnoptEvaluator(init(prob, SnoptOptimizer()))
    x = [2.0, 5.0]
    G = zeros(2)
    @test eval_objective(evaluator, x) ≈ -29.0
    eval_objective_gradient(evaluator, G, x)
    @test G ≈ [-4.0, -10.0]
    combined_G = zeros(2)
    @test eval_objective_and_gradient(evaluator, combined_G, x) ≈ -29.0
    @test combined_G ≈ [-4.0, -10.0]
    # An unconstrained problem has no constraint rows.
    @test evaluator.num_cons == 0
    @test size(evaluator.J) == (0, 2)
end
