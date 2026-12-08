module AbsorbedPowerTests
using Test, LinearAlgebra, StaticArrays
include(joinpath(@__DIR__, "..", "exterior_scattering.jl"))

@testset "absorbed power of a linear total pressure trace" begin
    vertices = [SVector(0.,0.,0.), SVector(2.,0.,0.), SVector(0.,1.,0.)]
    mesh = (; vertices, faces=[(1,2,3)], areas=[1.0], physical_tags=[2])
    wave = (ground=false, amplitude=1., origin=vertices[1], direction=SVector(0.,0.,-1.))
    power(p, y) = exterior_absorbed_power(mesh, p, wave, 1., y)
    y = Dict(2 => 0.25+0.8im)
    @test isapprox(power(zeros(3), y), 0.125)
    @test power(fill(-1.,3), y) == 0
    # Total pressure is 3i times the second barycentric basis function.
    # Integral of that basis function squared over a unit-area triangle is 1/6.
    @test isapprox(power([-1., -1+3im, -1.], y), 0.125 * 9/6)
    @test power(zeros(3), Dict(1 => 0.25)) == 0
    @test power(zeros(3), Dict()) == 0
end
end
