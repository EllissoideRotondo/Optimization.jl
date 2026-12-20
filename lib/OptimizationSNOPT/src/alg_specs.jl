# Co-located SciMLBase.alg_spec metadata for OptimizationSNOPT.

SciMLBase.alg_spec(::Type{<:SnoptOptimizer}) = SciMLBase.OptimizationAlgSpec(
    id = :snopt,
    name = "SNOPT",
    provider = :snopt,
    families = (:sqp,),
    coverage = :comprehensive,
    tags = (:external, :snopt),
)
