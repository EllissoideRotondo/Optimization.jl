using Pkg
using SafeTestsets
using SciMLTesting
using SNOPT: SNOPT

const TEST_GROUP = get(ENV, "OPTIMIZATION_TEST_GROUP", "All")

# QA (Aqua + JET) runs in an isolated environment (test/qa). activate_group_env
# develops the package under test (via `parent`) plus its in-repo `[sources]` siblings.
function activate_qa_env()
    return activate_group_env(joinpath(@__DIR__, "qa"))
end

# Core does not call the SNOPT library, so it runs on any machine.
if TEST_GROUP == "Core" || TEST_GROUP == "All"
    @time @safetestset "Core" include("core_tests.jl")
end

# Solver calls the licensed SNOPT library. test_groups.toml does not list it, so the
# shared CI does not run it; a machine with the library selects it by name. "All" runs
# it when the library is present.
if TEST_GROUP == "Solver"
    SNOPT.has_snopt() ||
        error("The Solver test group needs the SNOPT library, which was not found.")
    @time @safetestset "Solver" include("solver_tests.jl")
elseif TEST_GROUP == "All"
    if SNOPT.has_snopt()
        @time @safetestset "Solver" include("solver_tests.jl")
    else
        @info "SNOPT library not found: skipping the Solver test group"
    end
end

if TEST_GROUP == "QA"
    activate_qa_env()
    @safetestset "Quality Assurance" include("qa/qa.jl")
end
