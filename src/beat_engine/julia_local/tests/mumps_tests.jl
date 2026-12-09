# MUMPS Schur backend tests. MUMPS_seq_jll ships only with the macOS Metal environment, so run
# this under that project. Everything here runs on the CPU; no Metal device is needed:
#
#     julia --threads=2 --project=src/beat_engine/julia_metal src/beat_engine/julia_local/tests/mumps_tests.jl
using Test, StaticArrays, LinearAlgebra

ENV["BLAB_RUN_COUPLED_REFERENCE"] = "1"
ENV["BLAB_COUPLED_QUADRATURE_ORDER"] = "1"
ENV["BLAB_COUPLED_SINGULAR_ORDER"] = "1"

include(joinpath(@__DIR__, "..", "src", "BeatEngineCore.jl"))
using .BeatEngineCore
include(joinpath(@__DIR__, "..", "src", "BeatEngineCoupled.jl"))
using .BeatEngineCoupled
include(joinpath(@__DIR__, "coupled_condensed_test_setup.jl"))

@testset "MUMPS ships with this environment" begin
    @test !isnothing(Base.locate_package(BeatEngineCoupledCondensed.BeatEngineMumps.MUMPS_SEQ_PKGID))
    @test !isnothing(Base.locate_package(BeatEngineCoupledCondensed.BeatEngineMumps.OPENBLAS32_PKGID))
end

@testset "MUMPS LP64 BLAS selection" begin
    Mumps = BeatEngineCoupledCondensed.BeatEngineMumps
    ilp64_before = [(lib.libname, lib.interface) for lib in BLAS.get_config().loaded_libs if lib.interface == :ilp64]
    library = Mumps.mumps_library()
    @test library.available
    @test library.blas in ("accelerate", "openblas")
    # The forward fills only the LP64 slots MUMPS calls; Julia's own ILP64 BLAS is unchanged.
    @test [(lib.libname, lib.interface) for lib in BLAS.get_config().loaded_libs if lib.interface == :ilp64] ==
          ilp64_before
    accelerate = Sys.isapple() ? Base.Libc.Libdl.dlopen(Mumps.ACCELERATE_FRAMEWORK; throw_error=false) : nothing
    new_lapack = accelerate !== nothing &&
                 Base.Libc.Libdl.dlsym(accelerate, "zgemm\$NEWLAPACK"; throw_error=false) !== nothing
    preference = Mumps.mumps_blas_preference()
    if Sys.ARCH === :aarch64 && new_lapack && preference == "auto"
        # Where Accelerate's new interface exists, `auto` uses it unless its self-test failed,
        # in which case the loader recorded why and fell back to OpenBLAS32.
        @test library.blas == "accelerate" || !isempty(Mumps.ACCELERATE_SELF_TEST_FALLBACK[])
    elseif preference == "accelerate"
        @test library.blas == "accelerate"
    elseif preference == "openblas"
        @test library.blas == "openblas"
    end
    if library.blas == "accelerate"
        # Accelerate's thread-safe "new LAPACK" entry points, never its legacy ones.
        for name in ("zgemm", "ztrsm", "zgetrf", "zpotrf", "zsytrf")
            new_entry = Base.Libc.Libdl.dlsym(accelerate, name * "\$NEWLAPACK")
            legacy_entry = Base.Libc.Libdl.dlsym(accelerate, name * "_")
            @test BLAS.lbt_get_forward(name * "_", :lp64) == new_entry
            @test BLAS.lbt_get_forward(name * "_", :lp64) != legacy_entry
        end
        # Complex-returning and single-precision functions keep OpenBLAS32 (return-convention ABI).
        for name in ("zdotc_", "zdotu_", "cdotc_", "sdot_")
            @test BLAS.lbt_get_forward(name, :lp64) != something(
                Base.Libc.Libdl.dlsym(accelerate, chop(name) * "\$NEWLAPACK"; throw_error=false), C_NULL)
        end
        # A complex-returning call through the LP64 table still returns the right value.
        zdotc = BLAS.lbt_get_forward("zdotc_", :lp64)
        x = ComplexF64[1 + 2im, 3 - 1im]
        y = ComplexF64[2 - 1im, 1 + 1im]
        @test ccall(zdotc, ComplexF64, (Ref{Int32}, Ptr{ComplexF64}, Ref{Int32}, Ptr{ComplexF64}, Ref{Int32}),
            2, x, 1, y, 1) ≈ dot(x, y)
    end
    @test withenv(Mumps.mumps_blas_preference, "BLAB_MUMPS_BLAS" => nothing) == "auto"
    @test withenv(Mumps.mumps_blas_preference, "BLAB_MUMPS_BLAS" => "OpenBLAS") == "openblas"
    @test_throws "BLAB_MUMPS_BLAS" withenv(Mumps.mumps_blas_preference, "BLAB_MUMPS_BLAS" => "mkl")
end

include(joinpath(@__DIR__, "coupled_mumps_tests.jl"))

@testset "MUMPS without threshold pivoting" begin
    mumps = BeatEngineCoupledCondensed.BeatEngineMumps
    library = mumps.mumps_library()
    n = 600
    retained = collect(5:7:n)
    rows = Int[]; columns = Int[]; values = ComplexF64[]
    add!(i, j, v) = (push!(rows, i); push!(columns, j); push!(values, v);
                     i == j || (push!(rows, j); push!(columns, i); push!(values, v)))
    for i in 1:n
        add!(i, i, 6.0 + 0.3im * sin(i))
        i < n && add!(i, i + 1, -1.0 + 0.05im)
        i + 25 <= n && add!(i, i + 25, -0.7 - 0.02im)
    end
    matrix = sparse(rows, columns, values, n, n)

    # BLAB_MUMPS_NO_PIVOTING: the same Schur complement to rounding without threshold pivoting
    # (MUMPS's own default, CNTL(1) = -1, lets it choose 0.01 for this symmetric matrix).
    factor_with(pivoting_off) = withenv("BLAB_MUMPS_NO_PIVOTING" => pivoting_off) do
        solver = mumps.MumpsSchurSolver(library; threads=1)
        try
            mumps.mumps_analyse!(solver, matrix, retained)
            (mumps.mumps_factorize!(solver, matrix; symmetry_tolerance=0.0), mumps._cntl(solver.struc, 1))
        finally
            mumps.mumps_release!(solver)
        end
    end
    unpivoted, threshold_off = factor_with("1")
    pivoted, threshold_default = factor_with("0")
    @test threshold_off == 0.0 && threshold_default != 0.0
    @test norm(unpivoted - pivoted) <= 1e-12 * norm(pivoted)
    @test_throws "BLAB_MUMPS_NO_PIVOTING" withenv(mumps.mumps_no_pivoting, "BLAB_MUMPS_NO_PIVOTING" => "maybe")
    @test withenv(mumps.mumps_no_pivoting, "BLAB_MUMPS_NO_PIVOTING" => nothing)

    # The retry: eliminated unknowns in pairs with zero diagonals ([0 1; 1 0] blocks), so the first
    # pivot without pivoting is exactly zero (INFOG(1) = -10). The pivoted retry must still give the
    # Schur complement, and the next factorization starts without pivoting again.
    function zero_diagonal_pairs(n)
        rows = Int[]; columns = Int[]; values = ComplexF64[]
        add!(i, j, v) = (push!(rows, i); push!(columns, j); push!(values, v);
                         i == j || (push!(rows, j); push!(columns, i); push!(values, v)))
        for p in 1:2:(n - 20)
            add!(p + 1, p, 1.0 + 0.1im)
            p + 3 <= n - 20 && add!(p + 2, p, 0.2)
        end
        for i in (n - 19):n
            add!(i, i, 4.0 + 0.0im)
            add!(i, i - 20, 0.3 - 0.1im)
        end
        sparse(rows, columns, values, n, n)
    end
    pairs = zero_diagonal_pairs(60)
    kept = collect(41:60)
    eliminated = collect(1:40)
    dense = Matrix(pairs)
    reference = dense[kept, kept] - dense[kept, eliminated] * (dense[eliminated, eliminated] \ dense[eliminated, kept])
    withenv("BLAB_MUMPS_NO_PIVOTING" => "1") do
        solver = mumps.MumpsSchurSolver(library; threads=1)
        try
            mumps.mumps_analyse!(solver, pairs, kept)
            for _ in 1:2
                schur = @test_logs (:warn, r"without pivoting failed \(INFOG\(1\)=-10\)") mumps.mumps_factorize!(
                    solver, pairs; symmetry_tolerance=0.0)
                @test norm(schur - reference) <= 1e-12 * norm(reference)
                @test mumps._cntl(solver.struc, 1) == 0.0
            end
            @test solver.factorization_count == 2
        finally
            mumps.mumps_release!(solver)
        end
    end
end

@testset "MUMPS persistent workspace" begin
    mumps = BeatEngineCoupledCondensed.BeatEngineMumps
    library = mumps.mumps_library()
    n = 600
    retained = collect(5:7:n)
    rows = Int[]; columns = Int[]; values = ComplexF64[]
    add!(i, j, v) = (push!(rows, i); push!(columns, j); push!(values, v);
                     i == j || (push!(rows, j); push!(columns, i); push!(values, v)))
    for i in 1:n
        add!(i, i, 6.0 + 0.3im * sin(i))
        i < n && add!(i, i + 1, -1.0 + 0.05im)
        i + 25 <= n && add!(i, i + 25, -0.7 - 0.02im)
    end
    matrix = sparse(rows, columns, values, n, n)
    run(workspace) = withenv("BLAB_MUMPS_PERSISTENT_WORKSPACE" => workspace) do
        solver = mumps.MumpsSchurSolver(library; threads=1)
        try
            mumps.mumps_analyse!(solver, matrix, retained)
            first = mumps.mumps_factorize!(solver, matrix; symmetry_tolerance=0.0)
            # A refactorization reuses the buffer.
            second = mumps.mumps_factorize!(solver, 2 .* matrix; symmetry_tolerance=0.0)
            (first, second, length(solver.workspace), solver.struc.wk_user)
        finally
            mumps.mumps_release!(solver)
        end
    end
    first_on, second_on, kept, pointer_on = run("1")
    first_off, second_off, none, pointer_off = run("0")
    @test kept > 0 && pointer_on != C_NULL
    @test none == 0 && pointer_off == C_NULL
    @test first_on == first_off
    @test second_on == second_off
    @test_throws "BLAB_MUMPS_PERSISTENT_WORKSPACE" withenv(mumps.mumps_persistent_workspace,
        "BLAB_MUMPS_PERSISTENT_WORKSPACE" => "maybe")

end

@testset "MUMPS precompile state is released and reloads" begin
    mumps = BeatEngineCoupledCondensed.BeatEngineMumps
    library = mumps.mumps_library()
    @test library.available
    solver = mumps.MumpsSchurSolver(library; threads=1)
    @test solver.initialized
    mumps.reset_precompile_state!()
    @test !solver.initialized
    @test mumps.LIBRARY[] === nothing
    @test isempty(mumps.LIVE_SOLVERS)
    @test !mumps.ATEXIT_REGISTERED[]
    reloaded = mumps.mumps_library()
    @test reloaded.available
    @test reloaded.version == library.version
    @test mumps.ATEXIT_REGISTERED[]
    mumps.reset_precompile_state!()
end