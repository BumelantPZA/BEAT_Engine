# Outward mesh normal points into air. The Miki admittance is defined for
# velocity into the material, so the Robin coefficient has the opposite sign.
function validate_scatterer(mesh)
    # Opposed directed edges establish closure and consistent winding. Check
    # the signed volume of each connected shell independently.
    owner = Dict{Tuple{Int,Int},Int}()
    for (f,(a,b,c)) in enumerate(mesh.faces), edge in ((a,b),(b,c),(c,a))
        haskey(owner, edge) && error("Scatterer has duplicate or inconsistently oriented edges")
        owner[edge] = f
    end
    visited = falses(length(mesh.faces))
    for first_face in eachindex(mesh.faces)
        visited[first_face] && continue
        origin = SVector{3,Float64}(mesh.face_vertices[first_face][1])
        stack = [first_face]
        volume6 = 0.0
        while !isempty(stack)
            f = pop!(stack)
            visited[f] && continue
            visited[f] = true
            p,q,r = map(x -> SVector{3,Float64}(x) - origin, mesh.face_vertices[f])
            volume6 += dot(p, cross(q,r))
            a,b,c = mesh.faces[f]
            for edge in ((b,a),(c,b),(a,c))
                neighbor = get(owner, edge, 0)
                neighbor != 0 || error("Exterior scattering requires a closed surface")
                visited[neighbor] || push!(stack, neighbor)
            end
        end
        volume6 > 0 || error("Exterior scattering requires outward-oriented surface normals")
    end
end

function scattering_waves(system, port_ids, ::Type{T}) where {T}
    return map(port_ids) do id
        port = object_by_id(system["excitation_ports"], id, "excitation port")
        component = object_by_id(system["components"], port["component_id"], "component")
        p = component["parameters"]
        (direction=SVector{3,T}(p["direction"]), origin=SVector{3,T}(p["phase_origin_m"]),
         amplitude=T(p["amplitude_pa"]))
    end
end

incident_pressure(x, wave, signed_k) = wave.amplitude * cis(signed_k * dot(x - wave.origin, wave.direction))

function scattering_loads(mesh, waves, treatments, frequency::T, c, rho, omega, k) where {T}
    admittances = Dict(tag => miki_rigid_backed_surface_admittance(
        frequency, c, rho, T(spec["thickness_m"]), T(spec["flow_resistivity_pa_s_per_m2"]))
        for (tag, spec) in treatments)
    beta = Dict(tag => -neumann_scale(rho, omega) * y / T(3) for (tag, y) in admittances)
    weights = Complex{T}[get(beta, tag, zero(Complex{T})) for tag in mesh.physical_tags]
    signed_k = outgoing_wavenumber(k)
    loads = map(waves) do wave
        p = [incident_pressure(x, wave, signed_k) for x in mesh.vertices]
        map(eachindex(mesh.faces)) do f
            a,b,d = mesh.faces[f]
            # DP0 projection of incident flux with the degree-two triangle rule.
            vertices = mesh.face_vertices[f]
            centre_sum = sum(vertices)
            mean_pressure = sum(incident_pressure((3v + centre_sum)/T(6), wave, signed_k) for v in vertices)/T(3)
            q = im * signed_k * dot(mesh.normals[f], wave.direction) * mean_pressure
            weights[f] * (p[a] + p[b] + p[d]) - q
        end
    end
    return weights, loads, admittances
end

function exterior_absorbed_power(mesh, scattered, wave, signed_k, admittances)
    isempty(admittances) && return 0.0
    total = [p + incident_pressure(x, wave, signed_k) for (p,x) in zip(scattered, mesh.vertices)]
    watts = 0.0
    for (face, (a,b,c)) in enumerate(mesh.faces)
        y = get(admittances, mesh.physical_tags[face], nothing)
        isnothing(y) && continue
        p, q, r = ComplexF64(total[a]), ComplexF64(total[b]), ComplexF64(total[c])
        # Exact integral of |P1 pressure|^2 via the triangle mass matrix.
        mean_square = (abs2(p) + abs2(q) + abs2(r) + abs2(p+q+r)) / 12
        watts += 0.5 * real(y) * mesh.areas[face] * mean_square
    end
    return watts
end

function scattered_flux!(loads, pressures, weights, mesh)
    for (q, p) in zip(loads, pressures), (f, (a,b,c)) in enumerate(mesh.faces)
        q[f] += weights[f] * (p[a] + p[b] + p[c])
    end
end
