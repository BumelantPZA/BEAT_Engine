# Metal field evaluation for Float32: the same sums as the generic
# `evaluate_galerkin_field_metal` kernel, with fast sin/cos after a range reduction, Int32
# indexing, and the per-source data packed into float4s:
#   points4[s]  = (x, y, z, 0)       normals4[s] = (nx, ny, nz, 0)
#   weights4[s] = (p re, p im, q re, q im)  (weighted pressure and Neumann data, per call)

struct MetalFastFieldTables
    points4
    normals4
end

# Identity-keyed (an MtlArray key would be hashed by content); freed with the field cache.
const _metal_fast_field_tables = IdDict{Any,MetalFastFieldTables}()
const _metal_fast_field_lock = ReentrantLock()

function _release_metal_fast_field_tables!(cache::MetalFieldEvaluationCache)
    tables = lock(() -> pop!(_metal_fast_field_tables, cache.source_points, nothing), _metal_fast_field_lock)
    tables === nothing && return nothing
    Metal.unsafe_free!(tables.points4)
    Metal.unsafe_free!(tables.normals4)
    return nothing
end

function _metal_fast_field_tables_for(cache::MetalFieldEvaluationCache)
    lock(_metal_fast_field_lock) do
    get!(_metal_fast_field_tables, cache.source_points) do
        n = cache.source_count
        points = Array(cache.source_points)
        normals = Array(cache.source_normals)
        MetalFastFieldTables(
            MtlArray([_metal_float4(points[s, 1], points[s, 2], points[s, 3], 0.0f0) for s in 1:n]),
            MtlArray([_metal_float4(normals[s, 1], normals[s, 2], normals[s, 3], 0.0f0) for s in 1:n]),
        )
    end
    end
end

function _metal_fast_field_sources_kernel!(
    weights4, pressure, q_neumann, source_weights, source_faces, source_elements, basis_values, source_count::Int32,
)
    s = Int32(thread_position_in_grid_1d())
    s > source_count && return nothing
    @inbounds begin
        face1 = Int32(source_faces[s])
        face2 = Int32(source_faces[s + source_count])
        face3 = Int32(source_faces[s + Int32(2) * source_count])
        basis1 = basis_values[s]
        basis2 = basis_values[s + source_count]
        basis3 = basis_values[s + Int32(2) * source_count]
        weight = source_weights[s]
        p = (basis1 * pressure[face1] + basis2 * pressure[face2] + basis3 * pressure[face3]) * weight
        q = q_neumann[Int32(source_elements[s])] * weight
        weights4[s] = _metal_float4(real(p), imag(p), real(q), imag(q))
    end
    return nothing
end

# The fast sin/cos intrinsics are accurate only on [-pi, pi], so the phase is first reduced there
# (Cody-Waite, two constants). The distance comes from a precise sqrt: the phase k*r reaches ~1e3 rad
# at 20 kHz and 3 m, where the fast rsqrt's relative error becomes ~1e-3 rad per term (on SAWMOD
# 0.035 dB against the generic kernel at 17-20 kHz; with the precise sqrt 0.029 dB against a
# Float64 reference, where the generic Float32 kernel is at 0.030 dB).
@inline _metal_precise_sqrt(x::Float32) = sqrt(x)   # called from a @fastmath block: not rewritten
@inline function _metal_field_cis(phase)
    turns = round(phase * 0.15915494f0)
    reduced = fma(-turns, 6.2831855f0, phase) + turns * 1.7484555f-7   # fma keeps turns * hi exact
    return (_metal_fast_cos(reduced), _metal_fast_sin(reduced))
end

# Adds one source's double- and single-layer terms to each of ND drives' sums (drive-major
# weights4, `stride` sources per drive).
@inline _metal_field_update(pre, pim, weights4, s, stride, dr, di, gr, gi, ::Val{0}) = (pre, pim)
@inline function _metal_field_update(pre, pim, weights4, s, stride, dr, di, gr, gi, ::Val{D}) where {D}
    pre, pim = _metal_field_update(pre, pim, weights4, s, stride, dr, di, gr, gi, Val(D - 1))
    @inbounds w = weights4[s + Int32(D - 1) * stride]
    Base.@fastmath begin
        re = pre[D] + (dr * w[1].value - di * w[2].value - gr * w[3].value + gi * w[4].value)
        im = pim[D] + (dr * w[2].value + di * w[1].value - gr * w[4].value - gi * w[3].value)
    end
    return Base.setindex(pre, re, D), Base.setindex(pim, im, D)
end

# Partial sums for ND drives: one thread per (point, source chunk). Distance, Green's value and
# normal projection are computed once per (point, source) and applied to every drive, each summed
# in source order.
function _metal_fast_field_kernel!(
    partials, eval_points, points4, normals4, weights4, k::Float32,
    source_count::Int32, point_count::Int32, chunk_length::Int32, chunk_count::Int32, ::Val{ND},
) where {ND}
    linear_index = Int32(thread_position_in_grid_1d())
    linear_index > point_count * chunk_count && return nothing
    point_index = (linear_index - Int32(1)) % point_count + Int32(1)
    chunk_index = (linear_index - Int32(1)) ÷ point_count
    source_start = chunk_index * chunk_length + Int32(1)
    source_stop = min(source_count, source_start + chunk_length - Int32(1))
    inv_four_pi = 0.07957747154594767f0
    @inbounds x1 = eval_points[point_index]
    @inbounds x2 = eval_points[point_index + point_count]
    @inbounds x3 = eval_points[point_index + Int32(2) * point_count]
    potential_re = ntuple(_ -> 0.0f0, Val(ND))
    potential_im = ntuple(_ -> 0.0f0, Val(ND))
    s = source_start
    while s <= source_stop
        @inbounds sp = points4[s]
        Base.@fastmath begin
        r1 = sp[1].value - x1
        r2 = sp[2].value - x2
        r3 = sp[3].value - x3
        radius2 = r1 * r1 + r2 * r2 + r3 * r3
        if radius2 > 0.0f0
            @inbounds sn = normals4[s]
            radius = _metal_precise_sqrt(radius2)
            inv_radius = 1.0f0 / radius
            phase = k * radius
            green_scale = inv_radius * inv_four_pi
            c, sn_ = _metal_field_cis(phase)
            green_re = c * green_scale
            green_im = sn_ * green_scale
            normal_projection = (r1 * sn[1].value + r2 * sn[2].value + r3 * sn[3].value) * inv_radius
            double_re = (-green_re * inv_radius - green_im * k) * normal_projection
            double_im = (green_re * k - green_im * inv_radius) * normal_projection
            potential_re, potential_im = _metal_field_update(potential_re, potential_im, weights4, s, source_count,
                double_re, double_im, green_re, green_im, Val(ND))
        end
        end
        s += Int32(1)
    end
    stride = point_count * chunk_count
    d = 1
    while d <= ND
        @inbounds partials[linear_index + Int32(d - 1) * stride] = Complex(potential_re[d], potential_im[d])
        d += 1
    end
    return nothing
end

# Output-major work blocks retain each output's original point-major chunks.
# Only address selection differs from _metal_fast_field_kernel!: the arithmetic
# below, including the source loop and its fastmath boundaries, is unchanged.
function _metal_fast_field_outputs_kernel!(
    potentials, partials, eval_points, partitions, points4, normals4, weights4,
    k::Float32, source_count::Int32, work_count::Int32,
)
    linear_index = Int32(thread_position_in_grid_1d())
    linear_index > work_count && return nothing
    output = Int32(1)
    @inbounds while linear_index > partitions[output, 6] + partitions[output, 2] * partitions[output, 3]
        output += Int32(1)
    end
    @inbounds begin
        point_offset = partitions[output, 1]
        point_count = partitions[output, 2]
        chunk_count = partitions[output, 3]
        chunk_length = partitions[output, 4]
        partial_offset = partitions[output, 5]
        local_index = linear_index - partitions[output, 6]
    end
    point_index = (local_index - Int32(1)) % point_count + Int32(1)
    chunk_index = (local_index - Int32(1)) ÷ point_count
    source_start = chunk_index * chunk_length + Int32(1)
    source_stop = min(source_count, source_start + chunk_length - Int32(1))
    inv_four_pi = 0.07957747154594767f0
    @inbounds x1 = eval_points[Int32(3) * point_offset + point_index]
    @inbounds x2 = eval_points[Int32(3) * point_offset + point_index + point_count]
    @inbounds x3 = eval_points[Int32(3) * point_offset + point_index + Int32(2) * point_count]
    potential_re = ntuple(_ -> 0.0f0, Val(1))
    potential_im = ntuple(_ -> 0.0f0, Val(1))
    s = source_start
    while s <= source_stop
        @inbounds sp = points4[s]
        Base.@fastmath begin
        r1 = sp[1].value - x1
        r2 = sp[2].value - x2
        r3 = sp[3].value - x3
        radius2 = r1 * r1 + r2 * r2 + r3 * r3
        if radius2 > 0.0f0
            @inbounds sn = normals4[s]
            radius = _metal_precise_sqrt(radius2)
            inv_radius = 1.0f0 / radius
            phase = k * radius
            green_scale = inv_radius * inv_four_pi
            c, sn_ = _metal_field_cis(phase)
            green_re = c * green_scale
            green_im = sn_ * green_scale
            normal_projection = (r1 * sn[1].value + r2 * sn[2].value + r3 * sn[3].value) * inv_radius
            double_re = (-green_re * inv_radius - green_im * k) * normal_projection
            double_im = (green_re * k - green_im * inv_radius) * normal_projection
            potential_re, potential_im = _metal_field_update(potential_re, potential_im, weights4, s, source_count,
                double_re, double_im, green_re, green_im, Val(1))
        end
        end
        s += Int32(1)
    end
    @inbounds if chunk_count == Int32(1)
        potentials[point_offset + point_index] = Complex(potential_re[1], potential_im[1])
    else
        partials[partial_offset + local_index] = Complex(potential_re[1], potential_im[1])
    end
    return nothing
end

function _metal_fast_field_outputs_reduce_kernel!(potentials, partials, partitions, point_count::Int32)
    index = Int32(thread_position_in_grid_1d())
    index > point_count && return nothing
    output = Int32(1)
    @inbounds while index > partitions[output, 1] + partitions[output, 2]
        output += Int32(1)
    end
    @inbounds begin
        offset = partitions[output, 1]
        count = partitions[output, 2]
        chunks = partitions[output, 3]
        base = partitions[output, 5]
    end
    # A one-chunk result was written directly by the field kernel. Adding it
    # to +0 here would differ from the original path for a negative zero.
    chunks == Int32(1) && return nothing
    point_index = index - offset
    total_re = 0.0f0
    total_im = 0.0f0
    chunk_index = Int32(0)
    while chunk_index < chunks
        @inbounds value = partials[base + point_index + chunk_index * count]
        total_re += real(value)
        total_im += imag(value)
        chunk_index += Int32(1)
    end
    @inbounds potentials[index] = Complex(total_re, total_im)
    return nothing
end

function _metal_fast_field_reduce_kernel!(potentials, partials, point_count::Int32, chunk_count::Int32, drive_count::Int32)
    index = Int32(thread_position_in_grid_1d())
    index > point_count * drive_count && return nothing
    point_index = (index - Int32(1)) % point_count + Int32(1)
    drive = (index - Int32(1)) ÷ point_count
    base = drive * point_count * chunk_count
    total_re = 0.0f0
    total_im = 0.0f0
    chunk_index = Int32(0)
    while chunk_index < chunk_count
        @inbounds value = partials[base + point_index + chunk_index * point_count]
        total_re += real(value)
        total_im += imag(value)
        chunk_index += Int32(1)
    end
    @inbounds potentials[index] = Complex(total_re, total_im)
    return nothing
end

# Drives per kernel pass: each adds two live accumulators per thread. Every pass has this
# width, so the compiled bundle carries one field kernel specialization for any drive count.
const _METAL_FIELD_PASS_DRIVES = 4

"""
    evaluate_galerkin_field_metal_multi(eval_points, mesh, pressures, neumanns, k, cache)

`[evaluate_galerkin_field_metal(eval_points, mesh, p, q, k, cache) for (p, q) in zip(pressures, neumanns)]`,
with $(_METAL_FIELD_PASS_DRIVES) drives per kernel pass so the Green's function is evaluated
once per (point, source) for all of them. Each drive's sum is the single-drive sum to Float32
rounding (a different fastmath loop body), and does not depend on the other drives or their count.
Float64 and a single drive use one call per drive.
"""
function evaluate_galerkin_field_metal_multi(eval_points, mesh::BoundaryMesh{T}, pressures, neumanns, k::T,
                                             cache::MetalFieldEvaluationCache{T}) where {T<:AbstractFloat}
    drive_count = length(pressures)
    drive_count == length(neumanns) || throw(DimensionMismatch("Pressure and Neumann drive counts must match."))
    for (drive, (pressure, neumann)) in enumerate(zip(pressures, neumanns))
        length(pressure) == length(mesh.vertices) || throw(DimensionMismatch("Pressure drive $drive needs one value per mesh node."))
        length(neumann) == length(mesh.faces) || throw(DimensionMismatch("Neumann drive $drive needs one value per mesh face."))
    end
    if T !== Float32 || drive_count <= 1 || isempty(eval_points)
        return [evaluate_galerkin_field_metal(eval_points, mesh, p, q, k, cache) for (p, q) in zip(pressures, neumanns)]
    end
    k = outgoing_wavenumber(k)
    _require_metal!()
    results = Vector{Vector{ComplexF32}}(undef, drive_count)
    first_drive = 1
    while first_drive <= drive_count
        last_drive = min(drive_count, first_drive + _METAL_FIELD_PASS_DRIVES - 1)
        results[first_drive:last_drive] = _metal_fast_field_pass(eval_points, pressures[first_drive:last_drive],
                                                                 neumanns[first_drive:last_drive], Float32(k), cache)
        first_drive = last_drive + 1
    end
    return results
end

function _evaluate_galerkin_field_metal_fast(
    eval_points, pressure, q_neumann, k::Float32, cache::MetalFieldEvaluationCache; return_device::Bool=false,
)
    point_count = length(eval_points)
    tables = _metal_fast_field_tables_for(cache)
    d_eval_points = MtlArray(_metal_eval_point_arrays(eval_points, Float32))
    pressure_on_device = pressure isa MtlArray
    neumann_on_device = q_neumann isa MtlArray
    d_pressure = pressure_on_device ? pressure : MtlArray(ComplexF32.(pressure))
    d_neumann = neumann_on_device ? q_neumann : MtlArray(ComplexF32.(q_neumann))
    d_weights4 = MtlArray{_MetalFloat4}(undef, cache.source_count)
    d_potentials = Metal.zeros(ComplexF32, point_count)
    groupsize = 128
    _metal_launch(
        _metal_fast_field_sources_kernel!,
        cache.source_count,
        d_weights4, d_pressure, d_neumann, cache.source_weights, cache.source_faces, cache.source_elements,
        cache.basis_values, Int32(cache.source_count);
        groupsize=groupsize,
    )
    chunk_count = _metal_field_chunk_count(point_count, cache.source_count)
    chunk_length = cld(cache.source_count, chunk_count)
    d_partials = chunk_count == 1 ? d_potentials : Metal.zeros(ComplexF32, point_count * chunk_count)
    _metal_launch(
        _metal_fast_field_kernel!,
        point_count * chunk_count,
        d_partials, d_eval_points, tables.points4, tables.normals4, d_weights4, k,
        Int32(cache.source_count), Int32(point_count), Int32(chunk_length), Int32(chunk_count), Val(1);
        groupsize=groupsize,
    )
    if chunk_count > 1
        _metal_launch(
            _metal_field_reduce_partials_kernel!,
            point_count,
            d_potentials, d_partials, point_count, chunk_count;
            groupsize=groupsize,
        )
    end
    Metal.synchronize()
    result = return_device ? d_potentials : ComplexF32.(Array(d_potentials))
    Metal.unsafe_free!(d_eval_points)
    pressure_on_device || Metal.unsafe_free!(d_pressure)
    neumann_on_device || Metal.unsafe_free!(d_neumann)
    Metal.unsafe_free!(d_weights4)
    chunk_count == 1 || Metal.unsafe_free!(d_partials)
    return_device || Metal.unsafe_free!(d_potentials)
    return result
end

# One table row per output: point offset/count, chunk count/length, partial
# offset, and field-work offset. One-chunk outputs need no partial storage.
struct MetalFieldOutputPartition
    device_table
    partial_count::Int
    work_count::Int
end

function _prepare_metal_field_output_partition(point_counts, chunk_counts, source_count)
    table = Matrix{Int32}(undef, length(point_counts), 6)
    point_offset = partial_offset = work_offset = 0
    for (output, (n, c)) in enumerate(zip(point_counts, chunk_counts))
        table[output, :] = Int32[point_offset, n, c, cld(source_count, c), partial_offset, work_offset]
        point_offset += n
        c > 1 && (partial_offset += n * c)
        work_offset += n * c
    end
    return MetalFieldOutputPartition(MtlArray(table), partial_offset, work_offset)
end

# Request-owned observation blocks and partition tables. Quadrature-specific
# field caches may change per frequency, so partition tables are keyed by
# source count and the chunk override, then reused for that request.
struct MetalFieldOutputPoints
    device_points
    point_counts::Vector{Int}
    partitions::Dict{Tuple{Int,String},MetalFieldOutputPartition}
end

function _metal_field_output_partition!(points::MetalFieldOutputPoints, source_count::Int)
    key = (source_count, get(ENV, BEAT_METAL_FIELD_CHUNKS_ENV, "auto"))
    return get!(points.partitions, key) do
        chunks = [n == 0 ? 1 : _metal_field_chunk_count(n, source_count) for n in points.point_counts]
        _prepare_metal_field_output_partition(points.point_counts, chunks, source_count)
    end
end

# Enqueue only: callers own the buffers and wait before reading or freeing them.
function _metal_fast_field_outputs!(d_potentials, d_partials, d_eval_points, d_weights4,
                                    d_pressure, d_neumann, partition::MetalFieldOutputPartition,
                                    k::Float32, cache::MetalFieldEvaluationCache{Float32})
    tables = _metal_fast_field_tables_for(cache)
    groupsize = 128
    _metal_launch(
        _metal_fast_field_sources_kernel!,
        cache.source_count,
        d_weights4, d_pressure, d_neumann, cache.source_weights, cache.source_faces, cache.source_elements,
        cache.basis_values, Int32(cache.source_count);
        groupsize=groupsize,
    )
    _metal_launch(
        _metal_fast_field_outputs_kernel!,
        partition.work_count,
        d_potentials, d_partials, d_eval_points, partition.device_table,
        tables.points4, tables.normals4, d_weights4, k, Int32(cache.source_count), Int32(partition.work_count);
        groupsize=groupsize,
    )
    if partition.partial_count > 0
        _metal_launch(
            _metal_fast_field_outputs_reduce_kernel!,
            length(d_potentials),
            d_potentials, d_partials, partition.device_table, Int32(length(d_potentials));
            groupsize=groupsize,
        )
    end
    return nothing
end

function prepare_metal_field_output_points(point_sets)
    point_counts = [length(points) for points in point_sets]
    point_count = sum(point_counts)
    point_count == 0 && return MetalFieldOutputPoints(nothing, point_counts, Dict{Tuple{Int,String},MetalFieldOutputPartition}())
    _require_metal!()
    # Each block is vec(n_i × 3), not a column of a concatenated n_total × 3 matrix.
    points = Vector{Float32}(undef, 3 * point_count)
    point_offset = 0
    for (eval_points, n) in zip(point_sets, point_counts)
        points[3 * point_offset + 1:3 * (point_offset + n)] = vec(_metal_eval_point_arrays(eval_points, Float32))
        point_offset += n
    end
    device_points = nothing
    try
        device_points = MtlArray(points)
        return MetalFieldOutputPoints(device_points, point_counts, Dict{Tuple{Int,String},MetalFieldOutputPartition}())
    catch
        Metal.synchronize()
        device_points === nothing || Metal.unsafe_free!(device_points)
        rethrow()
    end
end

# Exterior sweeps know their field quadrature at request setup. Coupled sweeps
# can use the one-argument API and lazily prepare each selected source count.
function prepare_metal_field_output_points(point_sets, source_count::Int)
    points = prepare_metal_field_output_points(point_sets)
    points.device_points === nothing && return points
    try
        _metal_field_output_partition!(points, source_count)
        return points
    catch
        Metal.synchronize()
        release_metal_field_output_points!(points)
        rethrow()
    end
end

function release_metal_field_output_points!(points::MetalFieldOutputPoints)
    for partition in values(points.partitions)
        Metal.unsafe_free!(partition.device_table)
    end
    empty!(points.partitions)
    points.device_points === nothing || Metal.unsafe_free!(points.device_points)
    return nothing
end

"""
    evaluate_galerkin_field_metal_outputs(point_sets, pressure, neumann, k, cache; point_cache=nothing)

Evaluate one Float32 excitation at several outputs with one sources launch, one
field launch, at most one reduction launch, and one wait. Each output retains
its own source partition and the single-drive arithmetic used by
`evaluate_galerkin_field_metal`, including the unreduced result when chunks == 1.
Pass request-owned `prepare_metal_field_output_points(point_sets, source_count)`
to prepare observation blocks and partitions once before an exterior sweep. The
one-argument form caches partitions lazily by source count and chunk override
for changing coupled quadrature. Both forms reuse the blocks across frequencies;
release it alongside the solve's field caches with `release_metal_field_output_points!` after evaluation completes.
The `point_cache` is owned by one solve and matched by point counts only; callers must pass the cache built from the same point sets.
"""
function evaluate_galerkin_field_metal_outputs(point_sets, pressure, neumann, k::Float32,
                                               cache::MetalFieldEvaluationCache{Float32}; point_cache=nothing)
    k = outgoing_wavenumber(k)
    point_counts = [length(points) for points in point_sets]
    point_count = sum(point_counts)
    point_cache === nothing || point_cache.point_counts == point_counts ||
        throw(ArgumentError("Metal field point cache must match the output point blocks."))
    point_count == 0 && return [ComplexF32[] for _ in point_sets]
    _require_metal!()
    pressure_on_device = pressure isa MtlArray
    neumann_on_device = neumann isa MtlArray
    owns_points = point_cache === nothing
    d_pressure = d_neumann = d_weights4 = d_partials = d_potentials = nothing
    synchronized = false
    try
        owns_points && (point_cache = prepare_metal_field_output_points(point_sets))
        partition = _metal_field_output_partition!(point_cache, cache.source_count)
        d_pressure = pressure_on_device ? pressure : MtlArray(ComplexF32.(pressure))
        d_neumann = neumann_on_device ? neumann : MtlArray(ComplexF32.(neumann))
        d_weights4 = MtlArray{_MetalFloat4}(undef, cache.source_count)
        partial_count = partition.partial_count
        # The fast kernel writes every partial, even for empty source chunks; the
        # field kernel (chunks == 1) or the batched reducer writes every potential.
        d_partials = MtlArray{ComplexF32}(undef, partial_count)
        d_potentials = MtlArray{ComplexF32}(undef, point_count)
        _metal_fast_field_outputs!(d_potentials, d_partials, point_cache.device_points, d_weights4,
            d_pressure, d_neumann, partition, k, cache)
        Metal.synchronize()
        synchronized = true
        host = Array(d_potentials)
        results = Vector{Vector{ComplexF32}}(undef, length(point_counts))
        point_offset = 0
        for (index, n) in enumerate(point_counts)
            results[index] = host[point_offset + 1:point_offset + n]
            point_offset += n
        end
        return results
    finally
        # A failed allocation or launch may follow already committed GPU work.
        synchronized || Metal.synchronize()
        owns_points && point_cache !== nothing && release_metal_field_output_points!(point_cache)
        pressure_on_device || d_pressure === nothing || Metal.unsafe_free!(d_pressure)
        neumann_on_device || d_neumann === nothing || Metal.unsafe_free!(d_neumann)
        for buffer in (d_weights4, d_partials, d_potentials)
            buffer === nothing || Metal.unsafe_free!(buffer)
        end
    end
end

function _metal_fast_field_pass(eval_points, pressures, neumanns, k::Float32, cache::MetalFieldEvaluationCache)
    nd = length(pressures)
    1 <= nd <= _METAL_FIELD_PASS_DRIVES || throw(ArgumentError("A field pass takes 1 to $(_METAL_FIELD_PASS_DRIVES) drives."))
    width = _METAL_FIELD_PASS_DRIVES
    point_count = length(eval_points)
    source_count = cache.source_count
    tables = _metal_fast_field_tables_for(cache)
    groupsize = 128
    chunk_count = _metal_field_chunk_count(point_count, source_count)
    chunk_length = cld(source_count, chunk_count)
    uploads = Any[]
    d_eval_points = d_weights4 = d_partials = d_potentials = nothing
    synchronized = false
    try
        d_eval_points = MtlArray(_metal_eval_point_arrays(eval_points, Float32))
        d_weights4 = MtlArray{_MetalFloat4}(undef, source_count * width)
        # Every pass is `width` drives wide, so one kernel specialization serves every drive
        # count. Unused slots repeat the last drive's weights; their sums are discarded, and
        # each drive's sum uses only its own accumulators.
        for d in 1:width
            if d <= nd
                d_pressure = MtlArray(ComplexF32.(pressures[d]))
                d_neumann = MtlArray(ComplexF32.(neumanns[d]))
                push!(uploads, d_pressure, d_neumann)
            end
            _metal_launch(
                _metal_fast_field_sources_kernel!,
                source_count,
                view(d_weights4, (d - 1) * source_count + 1:d * source_count), uploads[end - 1], uploads[end],
                cache.source_weights, cache.source_faces, cache.source_elements, cache.basis_values, Int32(source_count);
                groupsize=groupsize,
            )
        end
        d_partials = MtlArray{ComplexF32}(undef, point_count * chunk_count * width)
        # With one chunk the field kernel's partials are the potentials, laid out drive-major as
        # below. Reducing them onto +0 would differ from evaluate_galerkin_field_metal for a
        # negative zero, so the reduction runs only for several chunks, as it does there.
        d_potentials = chunk_count == 1 ? d_partials : MtlArray{ComplexF32}(undef, point_count * width)
        _metal_launch(
            _metal_fast_field_kernel!,
            point_count * chunk_count,
            d_partials, d_eval_points, tables.points4, tables.normals4, d_weights4, k,
            Int32(source_count), Int32(point_count), Int32(chunk_length), Int32(chunk_count), Val(width);
            groupsize=groupsize,
        )
        if chunk_count > 1
            _metal_launch(
                _metal_fast_field_reduce_kernel!,
                point_count * width,
                d_potentials, d_partials, Int32(point_count), Int32(chunk_count), Int32(width);
                groupsize=groupsize,
            )
        end
        Metal.synchronize()
        synchronized = true
        host = Array(d_potentials)
        return [host[(d - 1) * point_count + 1:d * point_count] for d in 1:nd]
    finally
        # A failed allocation or launch may follow already committed GPU work.
        synchronized || Metal.synchronize()
        for buffer in uploads
            Metal.unsafe_free!(buffer)
        end
        d_eval_points === nothing || Metal.unsafe_free!(d_eval_points)
        d_weights4 === nothing || Metal.unsafe_free!(d_weights4)
        d_partials === nothing || Metal.unsafe_free!(d_partials)
        d_potentials === nothing || d_potentials === d_partials || Metal.unsafe_free!(d_potentials)
    end
end
