using QuantumHamiltonians
using Test
using LinearAlgebra: normalize, dot, \
using Random

# ~ 1.5 min
@testset "1D tests" begin
    include("1D.jl")
end

# ~ 2.5 min
@testset "2D tests" begin
    include("2D.jl")
end

# ~ 3 sec
@testset "x-space preconditioner tests" begin
    include("preconditioners.jl")
end
