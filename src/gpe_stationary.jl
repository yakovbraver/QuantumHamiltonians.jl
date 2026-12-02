"A version of `find_stationary` accepting `ψ₀` as a vector of analytic functions (one for each component)."
function find_stationary(qh::Union{PSpaceHamiltonian{Storage, R, T}, XSpaceHamiltonian{R, T}}, ψ₀::AbstractVector{<:Function},
                         g::AbstractMatrix{R}, μ::Union{R, AbstractVector{R}}, natoms::Union{Nothing, R, AbstractVector{R}}=nothing; searchreal=false,
                         Lz_avg::R=zero(R), Ω::R=zero(R), solver=NLS.NewtonRaphson, ls_solver=LS.KrylovJL_GMRES, ls_prec::Symbol=:none, ls_kwargs=(;), kwargs...) where {Storage, R, T}
    (;B, nc, ft) = qh

    # Prepare the input wf `ψ_input`. By default, its length is `nc*B`, but if `natoms` is passed then we need additional `nc` elements to represent the 𝜇s that are being optimised.
    # Add one chemical-potential unknown for fixed total 𝑁, or one per component for fixed component populations.
    if searchreal
        # sample each function in ψ₀ at points `ft.xs`
        ψ_input = Vector{R}(undef, nc*B + (isnothing(natoms) ? 0 : natoms isa Number ? 1 : nc))
        for c in 1:nc
            @views sample!(ψ_input[(c-1)B+1:c*B], ψ₀[c], ft.xs)
        end
    else # equations in x-space are complex: we need double the length
        ψ_input = Vector{R}(undef, 2nc*B + (isnothing(natoms) ? 0 : natoms isa Number ? 1 : 2nc))
        for c in 1:nc
            @views sample!(ψ_input[(c-1)*2B+1:(c-1)*2B+B], ψ_input[(c-1)*2B+B+1:c*2B], ψ₀[c], ft.xs)
        end
    end

    find_stationary(qh, ψ_input, g, μ, natoms; searchreal, Lz_avg, Ω, solver, ls_prec, ls_solver, ls_kwargs, kwargs...)
end

"A version of `find_stationary` accepting `ψ₀` as a vector of etiher D-dimensional arrays or flattened vectors, one for each component, representing discretised x-space functions."
function find_stationary(qh::Union{PSpaceHamiltonian{Storage, R, T}, XSpaceHamiltonian{R, T}}, ψ₀::AbstractVector{<:AbstractArray},
                         g::AbstractMatrix{R}, μ::Union{R, AbstractVector{R}}, natoms::Union{Nothing, R, AbstractVector{R}}=nothing; searchreal=false,
                         Lz_avg::R=zero(R), Ω::R=zero(R), solver=NLS.NewtonRaphson, ls_solver=LS.KrylovJL_GMRES, ls_prec::Symbol=:none, ls_kwargs=(;), kwargs...) where {Storage, R, T}
    (;B, nc) = qh

    # Prepare the input wf `ψ_input`. By default, its length is `nc*B`, but if `natoms` is passed then we need additional `nc` elements to represent the 𝜇s that are being optimised.
    # Add one chemical-potential unknown for fixed total 𝑁, or one per component for fixed component populations.
    if searchreal
        ψ_input = Vector{R}(undef, nc*B + (isnothing(natoms) ? 0 : natoms isa Number ? 1 : nc))
        for c in 1:nc
            copyto!(ψ_input, (c-1)B+1, ψ₀[c], 1, B) # copy `B` (= all) elements of `ψ₀[c]`, starting at 1st, to `ψ_input`, starting at element (c-1)B+1. `ψ₀[c]` might be D-dimensional, but `copyto!` automatically flattens it (i.e. treats it as a contiguous vector)
        end
    else
        ψ_input = Vector{R}(undef, 2nc*B + (isnothing(natoms) ? 0 : natoms isa Number ? 1 : 2nc))
        for c in 1:nc
            ψ_input[(c-1)*2B+1:(c-1)*2B+B] .= real.(vec(ψ₀[c])) # `ψ₀[c]` might be D-dimensional, but `copyto!` automatically flattens it (i.e. treats it as a contiguous vector)
            ψ_input[(c-1)*2B+B+1:c*2B] .= imag.(vec(ψ₀[c]))
        end
    end

    find_stationary(qh, ψ_input, g, μ, natoms; searchreal, Lz_avg, Ω, solver, ls_prec, ls_solver, ls_kwargs, kwargs...)
end

"""
Find the stationary state of the Gross-Pitaevskii equation (with nonlinearity matrix `g`) starting from the initial guess `ψ₀`.
Namely, solve the 𝑛-component system
    (𝐻𝑢)ᵢ + (∑ⱼ 𝑔ᵢⱼ|𝑢ⱼ|² - 𝜇ᵢ) 𝑢ᵢ = 0
The solver support the following modes:
    1. (Default). Number of atoms is not fixed, chemical potentials are fixed.
        Then `natoms=nothing`, while `μ` is a vector of 𝜇ᵢ's of each component. In the 1-component case, `μ` is a scalar (a vector of one element will also work, but scalar is preferred).
    2. Number of atoms in each component is fixed, chemical potentials are not fixed. In the 1-component case, this is not applicable -- use mode 3 instead.
        Then `natoms` is a vector of number of atoms in each component, while `μ` is a vector of guesses of 𝜇ᵢ of each component.
        The system is augmented with 𝑛 equations
            ∫𝑢ᵢ²d𝑥 - 𝑁ᵢ = 0
    3. Total number of atoms is fixed, chemical potentials are not fixed (but will be the same for all components).
        Then `natoms` is the total number of atoms (a scalar), while `μ` is an initial guess of 𝜇 (also a scalar). This works in the 1-component case as well.
        The system is augmented with the equation
            ∑ᵢ∫𝑢ᵢ²d𝑥 - 𝑁 = 0
    4. All modes 1-3 additionally support solving the GPE in the rotating frame, for a fixed value of angular momentum per particle ⟨𝐿ᶻ⟩/𝑁.
        This mode is activated by passing a nonzero value for the keyword argument `Lz_avg`. The rotation frequency Ω acts as a Lagrange multiplier; provide an initial guess using the keyword argument `Ω`.
        Currently this mode is supported ony for 2D `XSpaceHamiltonian`s using the `:cis` basis.
`ψ₀` can be:
    1. A vector of x-space analytic functions (one for each component);
    2. A vector of etiher D-dimensional arrays or flattened vectors, one for each component, representing discretised x-space functions.
    3. An x-space flattened vector, such as one obtained during diagonalisation. This is the format using throughout the solving; inputs of types 1 and 2 are converted to this type.
Keyword arguments:
    * `searchreal`: search for a real solution, applicable when the Hamiltonian is real (in x-space)
    * `solver`: a solver from NonlinearSolvers.jl, defaults to `NewtonRaphson`. Default termination mode is `AbsNormSafeBestTerminationMode` with L-inf norm with `abstol` defined in NonlinearSolve.
    * `ls_solver`: linear system solver from LinearSolve.jl, defaults to `KrylovJL_GMRES`. We do not construct a concrete Jacobian but rather declare its action on a vector.
      Autodiff will fail because it doesn't work with FFT, which we are using. Therefore, Krylov methods are used.
    * `ls_prec`: precodnitioner for the linear system. Currently only `:block_jacobi` is supported, and only for `XSpaceHamiltonian`.
    * `ls_kwargs`: a named tuple of keyword arguments to pass to the Krylov solver, such as `verbose` (0 or 1), `itmax`, `rtol`, `atol`, etc.
      Note that these are passed to the solver constructor [such as `KrylovJL_GMRES()`] rather than passing to `LinearSolve.solve()`.
Any additional keyword arguments, such as `abstol`, `maxiters`, `maxtime`, will be passed directly to `NonlinearSolve.solve()`.
Return a tuple `(xs, ys, …, ψ, μs, Ω)`, where `ψ` is a flattened x-space vector holding all components, while `μs` is a vector/scalar of the 
found chemical potential(s). If solving was performed under fixed 𝜇s given by the input `μ`, then the same input values are returned, i.e. `μs = μ`.
The found rotation frequency `Ω` is contained in the tuple only when solving in mode 4.
"""
function find_stationary(qh::Union{PSpaceHamiltonian{Storage, R, T}, XSpaceHamiltonian{R, T}}, ψ₀::AbstractVector{<:Number},
                         g::AbstractMatrix{R}, μ::Union{R, AbstractVector{R}}, natoms::Union{Nothing, R, AbstractVector{<:R}}=nothing; searchreal=false,
                         Lz_avg::R=zero(R), Ω::R=zero(R), solver=NLS.NewtonRaphson, ls_solver=LS.KrylovJL_GMRES, ls_prec::Symbol=:none, ls_kwargs=(;), kwargs...) where {Storage, R, T}
    ls_prec in (:none, :block_jacobi) || throw(ArgumentError("unsupported preconditioner `$ls_prec`. Available options: `:none`, `:block_jacobi`."))
    (;B, nc) = qh
    rotating = !iszero(Lz_avg)
    if rotating
        qh isa XSpaceHamiltonian || throw(ArgumentError("rotating-frame stationary solves are only implemented for XSpaceHamiltonian"))
        length(qh.xlims) == 2 || throw(ArgumentError("rotating-frame stationary solves require a 2D Hamiltonian"))
        qh.basis == :cis || throw(ArgumentError("rotating-frame stationary solves are only implemented for basis=:cis"))
        !searchreal || throw(ArgumentError("rotating-frame stationary solves require searchreal=false"))
    end
    N_isfixed = natoms isa Number # true if total number of atoms is fixed

    # make `μs_or_Ns` point to the right thing and prepare input state
    if searchreal
        nc_effective = nc
        g_input = g
        if isnothing(natoms) # = numbers of atoms are not fixed, but chemical potentials are
            μs_or_Ns = μ # so just pass the fixed chemical potentials
            ψ_input = ψ₀ # make a reference
        else  # total number of atoms or number of atoms in each component is fixed
            μs_or_Ns = natoms # pass the fixed numbers of atoms (a single number if total 𝑁 is fixed or a vector otherwise)
            nμ = N_isfixed ? 1 : nc
            if length(ψ₀) == nc*B + nμ # `ψ₀` already has the required extra elements for 𝜇s
                ψ_input = ψ₀ # then just make a reference
            else # `ψ₀` does not have the required `nc` extra elements for 𝜇s
                ψ_input = similar(ψ₀, nc*B + nμ) # make an array of required length
                copyto!(ψ_input, ψ₀)
            end
            # now set the final element(s) containing the initial chemical potential(s)
            ψ_input[end-nμ+1:end] .= μ # broadcast handles a scalar or a vector
        end
    else
        nc_effective = 2nc # real and imaginary parts are treated as two components
        g_input = kron(g, ones(2, 2))
        if isnothing(natoms) # = numbers of atoms are not fixed, but chemical potentials are
            μs_or_Ns = kron(μ, ones(2)) # do [μ₁, μ₂] -> [μ₁, μ₁, μ₂, μ₂]
            working_length = nc_effective*B
        elseif N_isfixed # total number of atoms is fixed
            μs_or_Ns = natoms # pass the fixed numbers of atoms (a single number if total 𝑁 is fixed or a vector otherwise)
            working_length = nc_effective*B + 1 # one shared chemical potential
        else # number of atoms in each component is fixed
            μs_or_Ns = kron(natoms, ones(2)) # do [𝑁₁, 𝑁₂] -> [𝑁₁, 𝑁₁, 𝑁₂, 𝑁₂]
            working_length = nc_effective*(B+1) # initial state must have `nc_effective` extra elements for 𝜇s
        end
        working_length += Int(rotating)

        if length(ψ₀) == working_length # = user used the helper methods, so `ψ₀` already has the correct length
            ψ_input = ψ₀
        else # = user passed a flattened state directly (rather than using the helper methods)
            ψ_input = Vector{R}(undef, working_length)
            @views for c in 1:nc
                ψ_input[(c-1)*2B+1:(c-1)*2B+B] .= real.(ψ₀[(c-1)B+1:c*B])
                ψ_input[(c-1)*2B+B+1:c*2B] .= imag.(ψ₀[(c-1)B+1:c*B])
            end 
        end
        
        # now can set final `nc` elements containing unknown 𝜇s, using the passed `μ` as the initial guess
        if N_isfixed
            ψ_input[end-Int(rotating)] = μ
        elseif natoms isa Vector
            ψ_input[end-nc_effective-Int(rotating)+1:end-Int(rotating)] .= kron(μ, ones(2)) # repeat each 𝜇 twice and assign
        end
        rotating && (ψ_input[end] = Ω)
    end

    if ls_prec == :block_jacobi
        qh isa XSpaceHamiltonian || throw(ArgumentError("preconditioning is only implemented for XSpaceHamiltonian"))
        μs = isnothing(natoms) ? (μ isa Number ? [μ] : μ) : zeros(R, nc) # the first case means 𝜇s are fixed, so use them (but make a vector if a number is passed in 1-component case); otherwise pass zeros
        n_μvars = isnothing(natoms) ? 0 : # determine the number of chemical-potential variables appended to the wave function
                          N_isfixed ? 1 : nc_effective
        prec = GPEJacobiPreconditioner(qh, g, nc_effective; searchreal, μs, N_isfixed, n_μvars, ir=Int(rotating))
    else
        prec = nothing
    end

    if nc_effective == 1 # the 1-component case can be treated more efficiently
        params = (qh, g[1], μs_or_Ns)
        jvp = isnothing(prec) ? jvp_gpe_stationary_1comp! :
                                (Jv, v, u, p) -> (update!(prec, u); jvp_gpe_stationary_1comp!(Jv, v, u, p))
        nlfunction = NLS.NonlinearFunction(gpe_stationary_1comp!; jvp)
        prob = NLS.NonlinearProblem(nlfunction, ψ_input, params)
    else
        # initialise the buffers for holding all double products
        u²_sum = Vector{R}(undef, B)
        u² = [similar(u²_sum) for _ in 1:nc_effective]
        uⱼvⱼ = [similar(u²_sum) for _ in 1:nc_effective]
        # if solving complex equations, then we need two buffers for applying the Hamiltonian
        if searchreal
            complex_buff1 = complex_buff2 = nothing
        else
            complex_buff1 = Vector{Complex{R}}(undef, B*nc)
            complex_buff2 = similar(complex_buff1)
        end
         
        Lᶻu = rotating ? Vector{Complex{R}}(undef, B*nc) : nothing
        Lᶻv = rotating ? similar(Lᶻu) : nothing
        params = (qh, g_input, μs_or_Ns, nc_effective, u², u²_sum, uⱼvⱼ, complex_buff1, complex_buff2, Lz_avg, Lᶻu, Lᶻv)
        jvp = isnothing(prec) ? jvp_gpe_stationary! :
                                (Jv, v, u, p) -> (update!(prec, u); jvp_gpe_stationary!(Jv, v, u, p))
        nlfunction = NLS.NonlinearFunction(gpe_stationary!; jvp)
        prob = NLS.NonlinearProblem(nlfunction, ψ_input, params) # use specialisation `NonlinearProblem{true, SciMLBase.FullSpecialize}` for production!
    end

    if !isnothing(prec) # if a preconditioner is requested, then append it to the keyword arguments for linear solve
        ls_kwargs = (;precs=(_, _) -> (LA.I, prec), ls_kwargs...)
    end
    nls_solver = solver(;linsolve=ls_solver(;ls_kwargs...))

    # we will pass on user's kwargs to NLS.solve, but we override some of NLS's defaults. User's kwargs will in turn override ours.
    finalkwargs = (;verbose=false, termination_condition=NLS.AbsNormSafeBestTerminationMode(Base.Fix1(maximum, abs)), kwargs...)
    sol = NLS.solve(prob, nls_solver; finalkwargs...)

    if searchreal
        if !isnothing(natoms) # solution has extra elements for 𝜇s -- extract them
            u_sol = sol.u[1:B*nc]
            μ_sol = N_isfixed ? sol.u[B*nc+1] : sol.u[B*nc+1:B*nc+nc]
        else # solution has no extra elements; 𝜇s have been fixed by the user
            u_sol = sol.u
            μ_sol = μ # for consistency, return back user's 𝜇s
        end
    else
        u_sol = complex_buff1 # make a reference
        # fill with the solution
        for c in 1:nc
            u_sol[(c-1)B+1:c*B] .= complex.(sol.u[(c-1)*2B+1:(c-1)*2B+B], sol.u[(c-1)*2B+B+1:c*2B])
        end
        if !isnothing(natoms) # solution has extra elements for 𝜇s -- extract them
            μ_sol = N_isfixed ? sol.u[B*nc_effective+1] : sol.u[B*nc_effective+1:2:B*nc_effective+nc_effective]
        else # solution has no extra elements; 𝜇s have been fixed by the user
            μ_sol = μ # for consistency, return back user's 𝜇s
        end 
    end

    xs = ntuple(i -> qh.ft.xs[:, i], size(qh.ft.xs, 2))
    return rotating ? (xs..., u_sol, μ_sol, sol.u[end]) : (xs..., u_sol, μ_sol)
end

"""
Update the x-space 𝑢′ vector of the 1-component real GPE
    𝑢′ = 𝐻𝑢 + 𝑔𝑢²𝑢 - 𝜇𝑢
(complex GPE is treated as two components, so [`gpe_stationary!`](@ref) is used instead).

If the number of atoms 𝑁 is fixed, then 𝜇 is unknown and is contained in the last element of `u`. The last element of `du` contains the residual 𝜇′ for the chemical potential.
An additional equation reads
    ∫𝑢²d𝑥 - 𝑁 = 0
which is coded as
    𝜇′ = ∫𝑢²d𝑥 - 𝑁

Used for finding the steady state with nonlinear solve (by solving for 𝑢′ = 𝜇′ = 0).
"""
@views function gpe_stationary_1comp!(du, u, params)
    qh, g, μ_or_N = params
    B = qh.B
    # make `μ` point to the chemical potentials: those contained in `μs_or_Ns` if 𝜇 is fixed, or last element of `u` otherwise
    μ_isfixed = length(u) == B # is 𝜇s are not fixed, then `length(u)` exceeds `B` because `u` then also contains 𝜇
    μ = μ_isfixed ? μ_or_N : u[end] # if 𝜇 is fixed, the `μ_or_N` contains the fixed chemical potential
    mul!(du[1:B], qh, u[1:B])
    # add g and μ terms
    @. du[1:B] += (g * abs2(u[1:B]) - μ) * u[1:B]
    if !μ_isfixed # then update the last element of `du` representing the residual ∫𝑢²d𝑥 - 𝑁. In this case, `μ_or_N` contains 𝑁.
        du[end] = norm²(u[1:B], qh) - μ_or_N
    end
    return
end

"""
Describes the action of the Jacobian of the 1-component GPE on an x-space vector 𝑣:
    𝐽𝑣 = 𝐻𝑣 + 3𝑔𝑢²𝑣 - 𝜇𝑣

If the number of atoms is fixed, then the last element of `v` and `u` is assumed to contain the chemical potential. Then, equation is
    𝐽𝑣 = 𝐻𝑣 + 3𝑔𝑢²𝑣 - 𝜇𝑣 - 𝑀𝑢
where 𝑀 is the last element of `v`, 𝜇 is the last element of `u`, and an additional equation reads
    𝐽𝑀 = 2∫𝑢𝑣d𝑥
Used for finding the steady state with nonlinear solve.
"""
@views function jvp_gpe_stationary_1comp!(Jv, v, u, params)
    qh, g, μ_or_N = params
    B = qh.B
    # make `μ` point to the chemical potentials: those contained in `μs_or_Ns` if 𝜇 is fixed, or last element of `u` otherwise
    μ_isfixed = length(u) == B # if 𝜇s are not fixed, then `length(u)` exceeds `B` because `u` then also contains 𝜇
    μ = μ_isfixed ? μ_or_N : u[end] # if 𝜇 is fixed, the `μ_or_N` contains the fixed chemical potential
    mul!(Jv[1:B], qh, v[1:B])
    # add g and μ terms
    @. Jv[1:B] += (3g * abs2(u[1:B]) - μ) * v[1:B]
    if !μ_isfixed # then subtract the additional term 𝑀𝑢 and update the last element of `Jv` representing the additional equation. In this case, `μ_or_N` contains 𝑁.
        @. Jv[1:B] -= v[end] * u[1:B] # subtract 𝑀𝑢
        # set 𝐽𝑀 = 2∫𝑢𝑣d𝑥
        Jv[end] = 2inner_prod(u[1:B], v[1:B], qh)
    end
    return
end

"""
Update the x-space 𝑢′ vector of the multi-component GPE
    𝑢′ᵢ = (𝐻𝑢)ᵢ + (∑ⱼ 𝑔ᵢⱼ𝑢ⱼ² - 𝜇ᵢ)𝑢ᵢ

If the numbers of atoms 𝑁ᵢ in each component are fixed, then 𝜇ᵢ are unknown and are contained in 𝑛 last elements of `u`. Last 𝑛 elements of `du` contain the residuals 𝜇ᵢ′ for the chemical potentials.
𝑛 additional equations read
    𝜇ᵢ′ = ∫𝑢ᵢ²d𝑥 - 𝑁

If only the total number of atoms 𝑁 is fixed, then there is a single unknown 𝜇, contained in the last element of `u`, and the residual is contained in the last elements of `du`.
An additional equation reads
    𝜇′ = ∑ᵢ∫𝑢ᵢ²d𝑥 - 𝑁

For rotating solves with fixed average angular momentum per particle `Lz_avg` = ⟨𝐿ᶻ⟩/𝑁, the final element of `u` is the unknown rotation frequency Ω.
The stationary equation gains `-Ω𝐿ᶻ𝑢`, and the final residual is the angular momentum per particle,
    (∑ᵢ Re∫𝑢ᵢ⁺𝐿ᶻ𝑢ᵢd𝑥) / (∑ᵢ∫|𝑢ᵢ|²d𝑥) - ⟨𝐿ᶻ⟩.

Used for finding the steady state with nonlinear solve.
"""
@views function gpe_stationary!(du, u::AbstractVector{R}, params) where R <: Real
    qh, g, μs_or_Ns, nc, u², u²_sum, uⱼvⱼ, complex_buff1, complex_buff2, Lz_avg, Lᶻu, Lᶻv = params # if "searchreal=true", then `nc` equals `xh.nc`, otherwise `nc` equals `2xh.nc`
    B = qh.B
    rotating = !iszero(Lz_avg)
    ir = Int(rotating)
    nμ = length(u) - B*nc - ir # number of slots of `u` used for the chemical potentials. If there are none, then chemical potentials are fixed.
    μs_arefixed = iszero(nμ)
    Ω = u[end] # if `!rotating`, the `u[end]` is not the frequency, but it won't be used in that case at all
    
    ### Linear part
    if isnothing(complex_buff1) # true in the "searchreal" case
        mul!(du[1:B*nc], qh, u[1:B*nc]) # taking a view because might contain extra elements for 𝜇
    else
        for c in 1:nc÷2
            complex_buff1[(c-1)B+1:c*B] .= complex.(u[(c-1)*2B+1:(c-1)*2B+B], u[(c-1)*2B+B+1:c*2B])
        end 
        mul!(complex_buff2, qh, complex_buff1)
        if rotating
            apply_Lz!(Lᶻu, complex_buff1, qh)
            @. complex_buff2 -= Ω * Lᶻu
        end
        for c in 1:nc÷2
            du[(c-1)*2B+1:(c-1)*2B+B] .= real.(complex_buff2[(c-1)B+1:c*B])
            du[(c-1)*2B+B+1:c*2B] .= imag.(complex_buff2[(c-1)B+1:c*B])
        end 
    end

    ### Nonlinear part
    # pre-calculate 𝑢ᵢ² for each component and store in `u²`
    for i in 1:nc
        @turbo @. u²[i] = u[(i-1)B+1:i*B]^2
    end
    # add (∑ⱼ𝑔ᵢⱼ𝑢ⱼ² - 𝜇ᵢ)𝑢ᵢ to `duᵢ`
    for i in 1:nc
        if isnothing(complex_buff1) || isodd(i) # if "searchreal" case or if odd, then recalculate `u²_sum`; on the contrary, for the complex case, on each even iteration this is not needed because can use `u²_sum` from the previous iteration 
            @turbo @. u²_sum = g[i, 1] * u²[1]
            for j in 2:nc
                g[i, j] == 0 && continue
                @turbo @. u²_sum += g[i, j] * u²[j]
            end
        end
        # make `μᵢ` point to the chemical potential: that contained in `μs_or_Ns[i]` if 𝜇s are fixed, or last elements of `u` otherwise
        μᵢ = μs_arefixed ? μs_or_Ns[i] :
             μs_or_Ns isa Number ? u[end-ir] : u[end-ir-nc+i]
        window = (i-1)B+1:i*B
        duᵢ = du[window] # must create a view separately for @turbo to work in the next line
        @turbo @. duᵢ += (u²_sum - μᵢ) * u[window]
    end
    if !μs_arefixed # then update last `nc` elements of `du` representing residuals ∫𝑢ᵢ²d𝑥 - 𝑁ᵢ. In this case, `μs_or_Ns` contains 𝑁ᵢs.
        if μs_or_Ns isa Number # then only тче total number of atoms is fixed -- will place (∑ᵢ∫𝑢ᵢ²d𝑥 - 𝑁) into the last element of `du`
            u²_sum = zero(μs_or_Ns) # for storing the sum ∑ᵢ∫𝑢ᵢ²d𝑥
            for i in 1:nc
                u²_sum += integrate(u²[i], qh)
            end
            du[end-ir] = u²_sum - μs_or_Ns
        else # numbers of atoms in each component are fixed -- will place (∫𝑢ᵢ²d𝑥 - 𝑁ᵢ) into `nc` last elements of `du` respectively
            if isnothing(complex_buff1) # true in the "searchreal" case
                for i in 1:nc
                    du[end-ir-nc+i] = integrate(u²[i], qh) - μs_or_Ns[i]
                end
            else # complex case: the integrals are ∫(𝑢ᵢ²+𝑢ᵢ₊₁²)d𝑥, but every second is the same 
                for i in 1:nc
                    if isodd(i) # then calculate ∫(𝑢ᵢ²+𝑢ᵢ₊₁²)d𝑥 - 𝑁ᵢ
                        du[end-ir-nc+i] = (integrate(u²[i], qh) + integrate(u²[i+1], qh)) - μs_or_Ns[i]
                    else # then use the result from the previous iteration
                        du[end-ir-nc+i] = du[end-ir-nc+i-1]
                    end
                end
            end
        end
    end
    if rotating # then caculate (∑ᵢ Re∫𝑢ᵢ⁺𝐿ᶻ𝑢ᵢd𝑥) / (∑ᵢ∫|𝑢ᵢ|²d𝑥) - ⟨𝐿ᶻ⟩ and store this in the last element of `du`
        N = zero(R)
        Lᶻ = zero(R)
        for c in 1:nc÷2
            N += integrate(u²[2c-1], qh) + integrate(u²[2c], qh)
            window = (c-1)*B+1:c*B
            Lᶻ += real(inner_prod(complex_buff1[window], Lᶻu[window], qh))
        end
        du[end] = Lᶻ / N - Lz_avg
    end
    return
end

"""
Describes the action of the Jacobian of the multi-component GPE on an x-space vector 𝑣:
    (𝐽𝑣)ᵢ = (𝐻𝑣)ᵢ + 2𝑢ᵢ∑ⱼ𝑔ᵢⱼ𝑢ⱼ𝑣ⱼ + (3𝑔ᵢᵢ𝑢ᵢ² + ∑ⱼ𝑔ᵢⱼ𝑢ⱼ² - 𝜇ᵢ)𝑣ᵢ   [∑ⱼ excludes 𝑖]

If the numbers of atoms in each component are fixed, then last 𝑛 elements of `v` and `u` are assumed to contain the chemical potentials. Then, equations are
    (𝐽𝑣)ᵢ = (𝐻𝑣)ᵢ + 2𝑢ᵢ∑ⱼ𝑔ᵢⱼ𝑢ⱼ𝑣ⱼ - 𝑀ᵢ𝑢ᵢ + (3𝑔ᵢᵢ𝑢ᵢ² + ∑ⱼ𝑔ᵢⱼ𝑢ⱼ² - 𝜇ᵢ)𝑣ᵢ   [∑ⱼ excludes 𝑖]
where 𝑀ᵢ are 𝑛 last elements of `v`, 𝜇ᵢ are 𝑛 last elements of `u`, and additional 𝑛 equations read
    𝐽𝑀ᵢ = 2∫d𝑥 𝑢ᵢ𝑣ᵢ
If the total number of atoms is fixed, then there is a single 𝜇, contained in the last element of `v` and `u`.
Equations (𝐽𝑣)ᵢ are the same, while an additional equation reads
    𝐽𝑀 = 2∑ᵢ∫d𝑥 𝑢ᵢ𝑣ᵢ

Used for finding the steady state with nonlinear solve.
"""
@views function jvp_gpe_stationary!(Jv, v::AbstractVector{R}, u, params) where R <: Real
    qh, g, μs_or_Ns, nc, u², u²_sum, uⱼvⱼ, complex_buff1, complex_buff2, Lz_avg, Lᶻu, Lᶻv = params
    B = qh.B
    rotating = !iszero(Lz_avg)
    ir = Int(rotating)
    nμ = length(u) - B*nc - ir # number of slots of `u` used for the chemical potentials. If there are none, then chemical potentials are fixed.
    μs_arefixed = iszero(nμ)
    Ω = u[end] # if `!rotating`, the `u[end]` is not the frequency, but it won't be used in that case at all
    
    ### Linear part
    if isnothing(complex_buff1) # true in the "searchreal" case
        mul!(Jv[1:B*nc], qh, v[1:B*nc]) # taking a view because might contain extra elements for 𝜇
    else
        for c in 1:nc÷2
            complex_buff1[(c-1)B+1:c*B] .= complex.(v[(c-1)*2B+1:(c-1)*2B+B], v[(c-1)*2B+B+1:c*2B])
        end 
        mul!(complex_buff2, qh, complex_buff1)
        if rotating
            apply_Lz!(Lᶻv, complex_buff1, qh)
            @. complex_buff2 -= Ω * Lᶻv
        end
        for c in 1:nc÷2
            Jv[(c-1)*2B+1:(c-1)*2B+B] .= real.(complex_buff2[(c-1)B+1:c*B])
            Jv[(c-1)*2B+B+1:c*2B] .= imag.(complex_buff2[(c-1)B+1:c*B])
        end
    end

    if rotating # then add real and imagianry parts of 𝛿Ω𝐿ᶻ𝑢 to first and second half of `Jv`
        for c in 1:nc÷2
            complex_buff1[(c-1)B+1:c*B] .= complex.(u[(c-1)*2B+1:(c-1)*2B+B], u[(c-1)*2B+B+1:c*2B])
        end
        apply_Lz!(Lᶻu, complex_buff1, qh)
        δΩ = v[end]
        for c in 1:nc÷2
            Jv[(c-1)*2B+1:(c-1)*2B+B] .-= δΩ .* real.(Lᶻu[(c-1)*B+1:c*B])
            Jv[(c-1)*2B+B+1:c*2B] .-= δΩ .* imag.(Lᶻu[(c-1)*B+1:c*B])
        end
    end
    
    ### Nonlinear part
    # pre-calculate products `uⱼvⱼ` and `uⱼ²`
    for j in 1:nc
        uⱼ = u[(j-1)B+1:j*B]
        vⱼ = v[(j-1)B+1:j*B]
        @turbo @. uⱼvⱼ[j] = uⱼ * vⱼ
        @turbo @. u²[j] = uⱼ^2
    end
    # add to `Jv` all nonlinear terms
    for i in 1:nc
        vᵢ = v[(i-1)B+1:i*B]
        uᵢ = u[(i-1)B+1:i*B]
        Jvᵢ = Jv[(i-1)B+1:i*B]
        # add 2𝑢ᵢ∑ⱼ𝑔ᵢⱼ𝑢ⱼ𝑣ⱼ to `Jvᵢ`
        j′ = i == 1 ? 2 : 1 # determine the first allowed index of the sum (1 by default, but 2 if i is 1)
        @turbo @. u²_sum = g[i,j′] * uⱼvⱼ[j′] # treat the first term of the sum separately to initialise `u²_sum`
        for j in j′+1:nc # add the remaining terms
            (j == i || g[i,j] == 0) && continue
            @turbo @. u²_sum += g[i,j] * uⱼvⱼ[j]
        end
        if !μs_arefixed
            δμ = μs_or_Ns isa Number ? v[end-ir] : v[end-ir-nc+i] # additional term if 𝜇s are not fixed;
            @. u²_sum -= δμ/2 # divide by 2 to compensate the overall factor in the next line
        end
        @turbo @. Jvᵢ += 2uᵢ * u²_sum
        # add (3𝑔ᵢᵢ𝑢ᵢ² + ∑ⱼ𝑔ᵢⱼ𝑢ⱼ² - 𝜇)𝑣ᵢ to `Jvᵢ`
        @turbo @. u²_sum = 3g[i,i] * u²[i]
        for j in 1:nc
            (j == i || g[i,j] == 0) && continue
            @turbo @. u²_sum += g[i,j] * u²[j]
        end
        # make `μᵢ` point to the chemical potential: that contained in `μs_or_Ns[i]` if 𝜇s are fixed, or last elements of `u` otherwise
        μᵢ = μs_arefixed ? μs_or_Ns[i] :
             μs_or_Ns isa Number ? u[end-ir] : u[end-ir-nc+i]
        @turbo @. Jvᵢ += (u²_sum - μᵢ) * vᵢ
    end
    if !μs_arefixed # then update last `nc` elements of `Jv` corresponding to the chemical potentials. In this case, `μs_or_Ns` contains 𝑁ᵢ's.
        if μs_or_Ns isa Number # then only the total number of atoms is fixed -- will place 2∑ᵢ∫𝑢ᵢ𝑣ᵢd𝑥 into the last element of `Jv`
            uᵢvᵢ_sum = zero(μs_or_Ns) # for storing the sum ∑ᵢ∫𝑢ᵢ𝑣ᵢd𝑥
            for i in 1:nc
                uᵢvᵢ_sum += integrate(uⱼvⱼ[i], qh)
            end
            Jv[end-ir] = 2uᵢvᵢ_sum
        else # numbers of atoms in each component are fixed -- will place 2∫𝑢ᵢ𝑣ᵢd𝑥 into `nc` last elements of `du` respectively
            if isnothing(complex_buff1) # true in the "searchreal" case
                for i in 1:nc
                    Jv[end-ir-nc+i] = 2integrate(uⱼvⱼ[i], qh)
                end
            else
                for i in 1:nc
                    if isodd(i) # then calculate 2∫(𝑢ᵢ𝑣ᵢ + 𝑢ᵢ₊₁𝑣ᵢ₊₁)d𝑥
                        Jv[end-ir-nc+i] = 2(integrate(uⱼvⱼ[i], qh) + integrate(uⱼvⱼ[i+1], qh))
                    else # then use the result from the previous iteration
                        Jv[end-ir-nc+i] = Jv[end-ir-nc+i-1]
                    end
                end
            end
        end
    end
    if rotating # then calculate 𝛿(𝐿ᶻ/𝑁) = (𝛿𝐿ᶻ)/𝑁 - 𝐿ᶻ𝛿𝑁/𝑁²
        N = zero(R)
        Lᶻ = zero(R)
        δN = zero(R)
        δLᶻ = zero(R)
        for c in 1:nc÷2
            ψ_window = (c-1)*B+1:c*B
            N += integrate(u²[2c-1], qh) + integrate(u²[2c], qh)
            δN += 2(integrate(uⱼvⱼ[2c-1], qh) + integrate(uⱼvⱼ[2c], qh))
            Lᶻ += real(inner_prod(complex_buff1[ψ_window], Lᶻu[ψ_window], qh))
            δLᶻ += 2real(inner_prod(complex_buff1[ψ_window], Lᶻv[ψ_window], qh))
        end
        Jv[end] = δLᶻ / N - Lᶻ * δN / N^2
    end
    return
end
