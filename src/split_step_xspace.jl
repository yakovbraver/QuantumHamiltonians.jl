"A type for storing the solution of the time-dependent GPE at a number of time points."
struct GPESolution{R, T}
    t::Vector{R}
    u::Vector{Vector{T}}
end

"""
Propagate the time-dependent GPE using split-step method, with `solver` being `:strang2`, `:_strang2`, or `:yoshida4` for real-time; `:lie1` or `:_lie1` for imaginary time.
The initial state `u` will be mutated during solving.
The equation is 𝜕ₜ𝜓 = 𝑟𝐻𝜓 + 𝑟𝑔|𝜓|²𝜓 with 𝑟 = -1 for imaginary-time solving and 𝑟 = -i for real-time.
We split as 𝜕ₜ𝜓 = 𝐿𝜓 + 𝑁𝜓 where 𝐿 = 𝑟(𝐩 - 𝐀)² while 𝑁 = 𝑟(𝑈 + 𝑔|𝜓|²𝜓).
Return a solution object `sol` with the intermediate solutions stored in `sol.u` and time moments in `sol.t`.
Intermediate solutions are saved `nsaves` times in addition to intial and final.
The less you save the faster it goes (and the smaller the energy drift) because not saving allows for combining the exponents between successive steps.
For nonzero vector potential, `:strang2` and `:yoshida4` require passing a matrix `𝛬` of analytic functions satisfying `𝜕ⁱ𝛬ⁱ = 𝐴ⁱ`, stored in the same shape as `xh.A`.
Passing `showprogress=Val(true)` will show the progress bar during propagation. Passing `Val(false)` optimises that away completely (we could use `Progress(n; enabled=false)`, but then `next!` is not a no-op).
"""
function split_step!(xh::XSpaceHamiltonian{R}, u::AbstractVector{T}, g::AbstractMatrix{R}, 𝛬::AbstractMatrix{<:Function}=fill(zero, size(xh.A));
                     T_max::R, dt::R, itime::Bool=false, nsaves::Integer=0, solver::Symbol, showprogress::Val) where {R, T}
    # prepare time moments
    ts = zero(R):dt:T_max
    n_t = length(ts)
    nsaves += 2 # add first and last moments
    nsaves = min(nsaves, n_t) # safeguard in case `nsaves > n_t`
    save_indices = round.(Int, range(1, n_t, length=nsaves)) # indices of time moments at which to save the solution
    (save_indices[end] == save_indices[end-1]) && (pop!(save_indices); nsaves -= 1) # last and pre-last might coincide, then remove one
    # prepare solution saving. `T` is the type of `u`, and it reflects the type (real/complex) of equation since this was determined in `propagate!`
    us = [similar(u) for _ in 1:nsaves]
    copy!(us[1], u)

    # prepare the p-space buffer
    uₚ = T <: Real && xh.basis != :cis ? xh.buff_real : xh.buff_complex
    # `u` is a copy of the input state, so it will be directly used for propagation

    # prepare reshaped views to avoid reshaping each time in `transform!`
    u_grid = reshape(u, size(xh.ft.plan_forward))
    uₚ_grid = reshape(uₚ, size(xh.ft.plan_forward))

    if any(!isempty, xh.A) # if at least one projection of 𝐀 is nonzero
        if itime
            return lie1_itime_nonzeroA!(xh, u, u_grid, uₚ, uₚ_grid, us, g, 𝛬, ts, save_indices, dt, showprogress)
        elseif solver == :strang2
            return strang2_nonzeroA!(xh, u, u_grid, uₚ, uₚ_grid, us, g, 𝛬, ts, save_indices, dt, showprogress)
        else
            return yoshida4_nonzeroA!(xh, u, u_grid, uₚ, uₚ_grid, us, g, 𝛬, ts, save_indices, dt, showprogress)
        end
    else # 𝐀 = 0
        if itime
            return lie1_itime!(xh, u, u_grid, uₚ, uₚ_grid, us, g, ts, save_indices, dt, solver, showprogress)
        elseif solver in (:strang2, :_strang2)
            return strang2!(xh, u, u_grid, uₚ, uₚ_grid, us, g, ts, save_indices, dt, solver, showprogress)
        else
            return yoshida4!(xh, u, u_grid, uₚ, uₚ_grid, us, g, ts, save_indices, dt, showprogress)
        end 
    end    
end

"""
Propagate `u` in imaginary time using 1st order Lie splitting exp(ℎ𝑁)exp(ℎ𝐿). Save intermediate solutions to `us` and return a `GPESolution` object.
Used when vector potential 𝐀 is not present.
For `solver=:lie1` (recommended), exp(ℎ𝑁) is the solution of 𝜕ₜ = -(𝑈 + 𝑔|𝜓|²)𝜓 with |𝜓|² frozen at the value in the beginning of this substep.
For `solver=:_lie1`, exp(ℎ𝑁) means using the exact solution (with |𝜓|² variable), which is 𝜓(ℎ) = 𝜓ₒexp(-𝑈ℎ) / √(1 + 𝑔|𝜓₀|²(1 - exp(-2𝑈ℎ))/𝑈); See https://doi.org/10.1137/S1064827503422956.
In our tests, 1st order splitting is more accurate than 2nd (or 4th), and `:lie1` always wins over `:_lie1`. Tested by comparing with Newton-Raphson results converged to machine precision.
"""
function lie1_itime!(xh, u, u_grid, uₚ, uₚ_grid, us, g, ts, save_indices, dt, solver, ::Val{ShowProgress}) where {ShowProgress}
    n_t = length(ts)
    nsave = 2

    exp_L = @. exp(-dt*xh.∇²)

    ShowProgress && (progress = ProgressMeter.Progress(n_t-1))
    if solver == :lie1 # splitting with frozen |𝜓|²
        for it in 2:n_t
            apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_L)
            @. u *= exp(-dt * (xh.U[1] + g[1] * abs2(u))) # apply exp(ℎ𝑁)
            normalize!(u, xh)
            if it == save_indices[nsave]
                copy!(us[nsave], u)
                nsave += 1
            end
            ShowProgress && ProgressMeter.next!(progress)
        end
    else # splitting with variable |𝜓|²
        # pre-compute exp(-𝑈ℎ) and 𝑔(1 - exp(-2𝑈ℎ))/𝑈)
        e1 = @. exp(-dt*xh.U[1])
        e2 = map(xh.U[1]) do U # compute the term 𝑔(1 - exp(-2𝑈ℎ))/𝑈; for 𝑈 = 0 exactly, enforce the limit 2ℎ𝑔; when 𝑈 is not exactly 0, expm1 / U converges to this limit by itself
            iszero(U) ? 2dt*g[1] : g[1] * -expm1(-2dt*U) / U
        end
        for it in 2:n_t
            apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_L)
            @. u *= e1 / √( 1 + e2*abs2(u) ) # compute 𝜓(ℎ) = 𝜓ₒexp(-𝑈ℎ) / √(1 + 𝑔|𝜓₀|²(1 - exp(-2𝑈ℎ))/𝑈)
            normalize!(u, xh)
            if it == save_indices[nsave]
                copy!(us[nsave], u)
                nsave += 1
            end
            ShowProgress && ProgressMeter.next!(progress)
        end
    end
    return GPESolution(ts[save_indices], us)
end

"""
Propagate `u` in imaginary time using 1st order Lie splitting exp(ℎ𝑁)exp(ℎ𝐿). Save intermediate solutions to `us` and return a `GPESolution` object.
Used when vector potential 𝐀 is present.
In our tests, 1st order splitting is more accurate than 2nd. Tested by comparing with Newton-Raphson results converged to machine precision.
"""
function lie1_itime_nonzeroA!(xh::XSpaceHamiltonian{R}, u, u_grid, uₚ, uₚ_grid, us, g, 𝛬::AbstractMatrix{Function}, ts, save_indices, dt, ::Val{ShowProgress}) where {R, ShowProgress}
    # plans for 1D transforms of 2D data
    plan_forward_x = FFTW.plan_fft(u_grid, 1)
    plan_backward_x = FFTW.plan_ifft(u_grid, 1)
    plan_forward_y = FFTW.plan_fft(u_grid, 2)
    plan_backward_y = FFTW.plan_ifft(u_grid, 2)
    
    # The first term of the sequence (for real-time) is cis(-ℎ𝑁/2) = cis(-ℎ(𝑈 + 𝑔|𝜓|²)/2), then goes cis(-𝛬ˣ). One could combine them into a single exponential.
    # However, we find a ~20% overall speed-up by pre-computing the exponential cis(-𝛬ˣ - ℎ𝑈/2), and keeping cis(-ℎ𝑔|𝜓|²/2) in the main loop.
    # This way the argument of the latter `cis` is usually less than π/4, resulting in a ~1.5x faster evaluation of `cis`.
    # For real-time, we precompute the terms `cis_Λˣ_U` = cis(𝛬ˣ - ℎ𝑈/2) and `cis_Λˣ⁺_U` = cis(𝛬ˣ⁺ - ℎ𝑈/2)
    # For itime, we precompute `cis_Λˣ_U` = cis(𝛬ˣ) and `cis_Λˣ⁺_U` = cis(𝛬ˣ⁺)exp(-ℎ𝑈)
    Λˣ_iszero = 𝛬[1] == zero
    Λˣ_U_bothzero = Λˣ_iszero && isnothing(xh.𝑈[1, 1]) && iszero(xh.Γ[1])
    cis_Λˣ = Vector{Complex{R}}(undef, (Λˣ_iszero ? 0 : xh.B))
    if !Λˣ_iszero
        cis_𝛬ˣ(x, y) = cis(𝛬[1](x, y) / xh.δ)
        sample!(cis_Λˣ, cis_𝛬ˣ, xh.ft.xs)
    end
    cis_Λˣ⁺_exp_U = Vector{Complex{R}}(undef, (Λˣ_U_bothzero ? 0 : xh.B))
    if !Λˣ_U_bothzero
        cis_𝛬ˣ⁺_exp_𝑈(x, y) = cis(-𝛬[1](x, y) / xh.δ) * exp((xh.𝑈[1, 1](x, y) - im*xh.Γ[1]/2) * -dt)
        sample!(cis_Λˣ⁺_exp_U, cis_𝛬ˣ⁺_exp_𝑈, xh.ft.xs)
    end
    cis_Λˣ_Λʸ = Vector{Complex{R}}(undef, xh.B) # at least one of 𝛬ˣ, 𝛬ʸ is not zero, so cis((𝛬ˣ-𝛬ʸ)/𝛿) will always be needed.
    _𝛬 = replace(𝛬, zero => Returns(zero(R))) # replace so that _𝛬 can be safely called with two arguments
    cis_𝛬ˣ_𝛬ʸ(x, y) = cis((_𝛬[1](x, y) - _𝛬[2](x, y)) / xh.δ)
    sample!(cis_Λˣ_Λʸ, cis_𝛬ˣ_𝛬ʸ, xh.ft.xs)

    exp_pˣ² = @. exp(-dt/2 * xh.∇[1]^2)
    exp_pʸ² = @. exp(-dt * xh.∇[2]^2)

    n_t = length(ts)
    nsave = 2
    b = -dt * g[1]

    ShowProgress && (progress = ProgressMeter.Progress(n_t-1))
    for it in 2:n_t
        if Λˣ_U_bothzero
            @. u *= exp(b * abs2(u))
        else
            @. u *= exp(b * abs2(u)) * cis_Λˣ⁺_exp_U
        end
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ², plan_forward_x, plan_backward_x)
        @. u *= cis_Λˣ_Λʸ
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pʸ², plan_forward_y, plan_backward_y)
        @. u *= conj(cis_Λˣ_Λʸ)
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ², plan_forward_x, plan_backward_x)
        !Λˣ_iszero && (@. u *= cis_Λˣ)
        normalize!(u, xh)
        if it == save_indices[nsave]
            copy!(us[nsave], u)
            nsave += 1
        end
        ShowProgress && ProgressMeter.next!(progress)
    end
    return GPESolution(ts[save_indices], us)
end

"""
Propagate `u` using 2nd order Strang splitting. Save intermediate solutions to `us` and return a `GPESolution` object.
For `solver=:strang2`, applies exp(ℎ𝑁/2)exp(ℎ𝐿)exp(ℎ𝑁/2), combining adjacent 𝑁-exponents when not saving during the present step.
For `solver=:_strang2`, applies the splitting in the order 𝐿/2|𝑁|𝐿/2. Compared to 𝑁/2|𝐿|𝑁/2, the steps during which saving is done are slower for larger `M`: ~2.75x for `M=128` (in 2D), although almost no difference for `M=64` (in 2D).
One the other hand, this scheme gives a ~2x smaller energy drift, although it might not matter because the drift is normally not appreciable anyway (on the order of 1e-7).
"""
function strang2!(xh, u, u_grid, uₚ, uₚ_grid, us, g, ts, save_indices, dt, solver, ::Val{ShowProgress}) where {ShowProgress}
    n_t = length(ts)
    nsave = 2

    exp_L = @. cis(-dt*xh.∇²)

    !isempty(xh.U[1]) && (Udt = @. -dt * xh.U[1])
    gdt = g[1] * -dt

    ShowProgress && (progress = ProgressMeter.Progress(n_t-1))
    if solver == :strang2 # then do 𝑁/2-𝐿-𝑁/2
        !isempty(xh.U[1]) && (Udt_2 = @. -dt/2 * xh.U[1])
        gdt_2 = g[1] * -dt/2
        # apply exp(ℎ𝑁/2)
        if isempty(xh.U[1])
            @. u *= cis(gdt_2 * abs2(u))
        else
            @. u *= cis(gdt_2 * abs2(u) + Udt_2)
        end
        for it in 2:n_t
            apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_L)
            if it == save_indices[nsave] # if needs saving during this step, then apply exp(ℎ𝑁/2), save, and apply exp(ℎ𝑁/2) again to start the next step
                if isempty(xh.U[1])
                    @. u *= cis(gdt_2 * abs2(u))
                else
                @. u *= cis(gdt_2 * abs2(u) + Udt_2)
                end
                copy!(us[nsave], u)
                nsave += 1
                # apply exp(ℎ𝑁/2) to start the next iteration, but not needed in the very end
                if it < n_t
                    if isempty(xh.U[1])
                        @. u *= cis(gdt_2 * abs2(u))
                    else
                        @. u *= cis(gdt_2 * abs2(u) + Udt_2)
                    end
                end
            else # if don't need to save during this step, then apply exp(ℎ𝑁)
                if isempty(xh.U[1])
                    @. u *= cis(gdt * abs2(u))
                else
                    @. u *= cis(gdt * abs2(u) + Udt)
                end
            end
            ShowProgress && ProgressMeter.next!(progress)
        end
    else
        exp_L_2 = @. cis(-dt*xh.∇²/2)
        # apply exp(ℎ𝑁/2)
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_L_2)
        for it in 2:n_t
            if isempty(xh.U[1])
                @. u *= cis(gdt * abs2(u))
            else
                @. u *= cis(gdt * abs2(u) + Udt)
            end
            if it == save_indices[nsave] # if needs saving during this step, then apply exp(ℎ𝑁/2), save, and apply exp(ℎ𝑁/2) again to start the next step
                apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_L_2)
                copy!(us[nsave], u)
                nsave += 1
                # apply exp(ℎ𝑁/2) to start the next iteration, but not needed in the very end
                if it < n_t
                    apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_L_2)
                end
            else # if don't need to save during this step, then apply exp(ℎ𝑁)
                apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_L)
            end
            ShowProgress && ProgressMeter.next!(progress)
        end
    end
    return GPESolution(ts[save_indices], us)
end

"""
Propagate `u` using 4th order Yoshida splitting. Save intermediate solutions to `us` and return a `GPESolution` object.
Applies exp(ℎ𝑎₁𝐿) exp(ℎ𝑏₁𝑁)exp(ℎ𝑎₂𝐿) exp(ℎ𝑏₂𝑁)exp(ℎ𝑎₂𝐿) exp(ℎ𝑏₁𝑁)exp(ℎ𝑎₁𝐿) but combines adjacent 𝐿-exponents in real-time propagation and not saving during the present step.
"""
function yoshida4!(xh, u, u_grid, uₚ, uₚ_grid, us, g, ts, save_indices, dt, ::Val{ShowProgress}) where {ShowProgress}
    n_t = length(ts)
    nsave = 2

    # scheme coefficients, including the minuses from the exponents
    c = 1/(2-2^(1/3))
    a1 = -c/2 * dt;  a2 = -(1-c)/2 * dt
    b1 = -c   * dt;  b2 = -(1-2c)  * dt
    # prepare exponentials that apply the Laplacian
    exp_a₁L = @. cis(a1 * xh.∇²)
    exp_a₂L = @. cis(a2 * xh.∇²)
    exp_2a₁L = @. cis(2a1 * xh.∇²)

    ShowProgress && (progress = ProgressMeter.Progress(n_t-1))
    apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_a₁L)
    for it in 2:n_t
        @. u *= cis(b1 * (xh.U[1] + g[1] * abs2(u)))
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_a₂L)
        @. u *= cis(b2 * (xh.U[1] + g[1] * abs2(u)))
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_a₂L)
        @. u *= cis(b1 * (xh.U[1] + g[1] * abs2(u)))
        
        if it == save_indices[nsave] # if needs saving during this step, then apply exp(𝑎₁ℎ𝐿), save, and apply exp(𝑎₁ℎ𝐿) again to start the next step
            apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_a₁L)
            copy!(us[nsave], u)
            nsave += 1
            # apply exp(𝑎₁ℎ𝐿) to start the next iteration, but not needed in the very end
            if it < n_t
                apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_a₁L)
            end
        else # if don't need to save during this step, then apply exp(2𝑎₁ℎ𝐿)
            apply_exp_p²!(u_grid, uₚ, uₚ_grid, xh.ft, exp_2a₁L)
        end
        ShowProgress && ProgressMeter.next!(progress)
    end
    return GPESolution(ts[save_indices], us)
end

"""
Propagate `u` in real time using 2nd order Strang splitting
    exp(ℎ𝑁/2)exp(ℎ𝐿/2)exp(ℎ𝑁/2)
for nonzero vector potential.
The middle exponent with the linear operator 𝐿 = 𝑟(𝐩 - 𝐀)² is also Strang-split into
    exp(ℎ𝑟(𝑝ˣ - 𝐴ˣ)²/2)exp(ℎ𝑟(𝑝ʸ - 𝐴ʸ)²)exp(ℎ𝑟(𝑝ˣ - 𝐴ˣ)²/2).
Each exponent is then applied as
    exp(ℎ𝑟(𝑝ʸ - 𝐴ʸ)²) = exp(i𝛬ʸ)exp(ℎ𝑟𝑝ʸ²)exp(-i𝛬ʸ),
which is an exact identity. For real-time propagation, 𝑟 = -i.
Save intermediate solutions to `us` and return a `GPESolution` object.
If 𝑈 is zero and the gauge is such that either 𝐴ˣ or 𝐴ʸ is zero (e.g. Landau gauge), it is better to choose 𝐴ˣ = 0 (computation will run slightly faster since multiplication by exp(±i𝛬ˣ - 𝑟ℎ𝑈/2) will be omitted).
If decay Γ nonzero, then the norm decays during the steps, and we get the lie-vs-_lie situation as in imaginary-time propagation. We use the freezing approach, but solving with decay has not been tested.
"""
function strang2_nonzeroA!(xh::XSpaceHamiltonian{R}, u, u_grid, uₚ, uₚ_grid, us, g, 𝛬::AbstractMatrix{Function}, ts, save_indices, dt, ::Val{ShowProgress}) where {R, ShowProgress}
    # plans for 1D transforms of 2D data
    plan_forward_x = FFTW.plan_fft(u_grid, 1)
    plan_backward_x = FFTW.plan_ifft(u_grid, 1)
    plan_forward_y = FFTW.plan_fft(u_grid, 2)
    plan_backward_y = FFTW.plan_ifft(u_grid, 2)
    
    exp_pˣ² = @. cis(-dt/2 * xh.∇[1]^2)
    exp_pʸ² = @. cis(-dt * xh.∇[2]^2)

    # The first term of the sequence is cis(-ℎ𝑁/2) = cis(-ℎ(𝑈 + 𝑔|𝜓|²)/2), then goes cis(-𝛬ˣ). One could combine them into a single exponential.
    # However, we find a ~20% overall speed-up by pre-computing the exponential cis(-𝛬ˣ - ℎ𝑈/2), and keeping cis(-ℎ𝑔|𝜓|²/2) separately in the main loop.
    # This way the argument of the latter `cis` is usually less than π/4, resulting in a ~1.5x faster evaluation of `cis`.
    # Thus, we precompute the terms `cis_Λˣ_U` = cis(𝛬ˣ - ℎ𝑈/2) and `cis_Λˣ⁺_U` = cis(-𝛬ˣ - ℎ𝑈/2).
    # If not saving during the present step, then cis(-ℎ(𝑈 + 𝑔|𝜓|²)/2)cis(-𝛬ˣ) can be combined with cis(-ℎ(𝑈 + 𝑔|𝜓|²)/2)cis(+𝛬ˣ) yielding cis(-ℎ(𝑈 + 𝑔|𝜓|²)). Again we find that having cis(-ℎ𝑈) precomputed is faster
    _𝛬 = replace(𝛬, zero => Returns(zero(R))) # replace so that _𝛬 can be safely called with two arguments
    U_iszero = isnothing(xh.𝑈[1, 1]) && iszero(xh.Γ[1])
    Λˣ_U_bothzero = 𝛬[1] == zero && U_iszero
    cis_Λˣ_U = Vector{Complex{R}}(undef, (Λˣ_U_bothzero ? 0 : xh.B))
    cis_Λˣ⁺_U = similar(cis_Λˣ_U)
    if !Λˣ_U_bothzero
        cis_𝛬ˣ_𝑈(x, y) = cis(_𝛬[1](x, y) / xh.δ + (xh.𝑈[1, 1](x, y) - im*xh.Γ[1]/2) * -dt/2)
        sample!(cis_Λˣ_U, cis_𝛬ˣ_𝑈, xh.ft.xs)
        cis_𝛬ˣ⁺_𝑈(x, y) = cis(-_𝛬[1](x, y) / xh.δ + (xh.𝑈[1, 1](x, y) - im*xh.Γ[1]/2) * -dt/2)
        sample!(cis_Λˣ⁺_U, cis_𝛬ˣ⁺_𝑈, xh.ft.xs)
    end
    cis_Λˣ_Λʸ = Vector{Complex{R}}(undef, xh.B) # at least one of 𝛬ˣ, 𝛬ʸ is not zero, so cis((𝛬ˣ-𝛬ʸ)/𝛿) will always be needed.
    cis_𝛬ˣ_𝛬ʸ(x, y) = cis((_𝛬[1](x, y) - _𝛬[2](x, y)) / xh.δ)
    sample!(cis_Λˣ_Λʸ, cis_𝛬ˣ_𝛬ʸ, xh.ft.xs)

    cis_U = Vector{Complex{R}}(undef, (U_iszero ? 0 : xh.B))
    if !U_iszero
        cis_𝑈(x, y) = cis(-dt * (xh.𝑈[1, 1](x, y) - im*xh.Γ[1]/2))
        sample!(cis_U, cis_𝑈, xh.ft.xs)
    end
    
    n_t = length(ts)
    nsave = 2
    gdt_2 = -g[1] * dt / 2
    gdt = -g[1] * dt

    if Λˣ_U_bothzero
        @. u *= cis(gdt_2 * abs2(u))
    else
        @. u *= cis(gdt_2 * abs2(u)) * cis_Λˣ⁺_U
    end

    ShowProgress && (progress = ProgressMeter.Progress(n_t-1))
    for it in 2:n_t
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ², plan_forward_x, plan_backward_x)
        @. u *= cis_Λˣ_Λʸ
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pʸ², plan_forward_y, plan_backward_y)
        @. u *= conj(cis_Λˣ_Λʸ) # compiler optimises `conj` to no extra cost
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ², plan_forward_x, plan_backward_x)
        if it == save_indices[nsave]
            if Λˣ_U_bothzero
                @. u *= cis(gdt_2 * abs2(u))
            else
                @. u *= cis(gdt_2 * abs2(u)) * cis_Λˣ_U
            end
            copy!(us[nsave], u)
            nsave += 1
            if it < n_t
                if Λˣ_U_bothzero
                    @. u *= cis(gdt_2 * abs2(u))
                else
                    @. u *= cis(gdt_2 * abs2(u)) * cis_Λˣ⁺_U
                end
            end
        else
            if U_iszero
                @. u *= cis(gdt * abs2(u))
            else
                @. u *= cis(gdt * abs2(u)) * cis_U
            end
        end
        ShowProgress && ProgressMeter.next!(progress)
    end
    return GPESolution(ts[save_indices], us)
end

"""
Propagate `u` in real time using 4th order Yoshida splitting
    exp(ℎ𝑎₁𝑁) exp(ℎ𝑏₁𝐿)exp(ℎ𝑎₂𝑁) exp(ℎ𝑏₂𝐿)exp(ℎ𝑎₂𝑁) exp(ℎ𝑏₁𝐿)exp(ℎ𝑎₁𝑁)
for nonzero vector potential.
Each kinetic exponent exp(ℎ𝑏𝐿) = exp(-iℎ𝑏(𝐩 - 𝐀)²) is additionally fourth-order split into its 𝑥 and 𝑦 components.
Save intermediate solutions to `us` and return a `GPESolution` object.
"""
function yoshida4_nonzeroA!(xh::XSpaceHamiltonian{R}, u, u_grid, uₚ, uₚ_grid, us, g, 𝛬::AbstractMatrix{Function}, ts, save_indices, dt, ::Val{ShowProgress}) where {R, ShowProgress}
    # plans for 1D transforms of 2D data
    plan_forward_x = FFTW.plan_fft(u_grid, 1)
    plan_backward_x = FFTW.plan_ifft(u_grid, 1)
    plan_forward_y = FFTW.plan_fft(u_grid, 2)
    plan_backward_y = FFTW.plan_ifft(u_grid, 2)

    # Outer Yoshida coefficients, including the minuses from the exponents.
    # The `a` coefficients belong to the local nonlinear+potential exponent exp(ℎ𝑎𝑁),
    # and the `b` coefficients to the linear kinetic exponent exp(ℎ𝑏𝐿).
    c = 1/(2-2^(1/3))
    a1 = -c/2 * dt;  a2 = -(1-c)/2 * dt
    b1 = -c   * dt;  b2 = -(1-2c)  * dt

    # Return a tuple of the four exponents resulting from the 4th order splitting of
    #   exp(ℎ𝑏𝐿) = exp(-iℎ𝑏(𝐩 - 𝐀)²) ≈ exp(ℎ𝑏𝛼₁𝐾ʸ) exp(ℎ𝑏𝛽₁𝐾ʸ)exp(ℎ𝑏𝛼₂𝐾ʸ) exp(ℎ𝑏𝛽₂ʸ)exp(ℎ𝑏𝛼₂𝐾ʸ) exp(ℎ𝑏𝛽ʸ)exp(ℎ𝑏𝛼₁𝐾ʸ)
    # where 𝐾ⁱ = -i(𝑝ⁱ - 𝐴ⁱ)².
    function exp_bL(b)
        exp_pˣ²₁ = @. cis(b * c/2 * xh.∇[1]^2)
        exp_pˣ²₂ = @. cis(b * (1-c)/2 * xh.∇[1]^2)
        exp_pʸ²₁ = @. cis(b * c * xh.∇[2]^2)
        exp_pʸ²₂ = @. cis(b * (1-2c) * xh.∇[2]^2)
        return exp_pˣ²₁, exp_pˣ²₂, exp_pʸ²₁, exp_pʸ²₂
    end
    exp_b₁L = exp_bL(b1)
    exp_b₂L = exp_bL(b2)

    _𝛬 = replace(𝛬, zero => Returns(zero(R))) # replace so that _𝛬 can be safely called with two arguments
    Λˣ_iszero = 𝛬[1] == zero
    cis_Λˣ = Vector{Complex{R}}(undef, (Λˣ_iszero ? 0 : xh.B))
    if !Λˣ_iszero
        cis_𝛬ˣ(x, y) = cis(_𝛬[1](x, y) / xh.δ)
        sample!(cis_Λˣ, cis_𝛬ˣ, xh.ft.xs)
    end
    cis_Λˣ_Λʸ = Vector{Complex{R}}(undef, xh.B) # at least one of 𝛬ˣ, 𝛬ʸ is not zero, so this is always needed.
    cis_𝛬ˣ_𝛬ʸ(x, y) = cis((_𝛬[1](x, y) - _𝛬[2](x, y)) / xh.δ)
    sample!(cis_Λˣ_Λʸ, cis_𝛬ˣ_𝛬ʸ, xh.ft.xs)

    U_iszero = isnothing(xh.𝑈[1, 1]) && iszero(xh.Γ[1])
    cis_a₁U = Vector{Complex{R}}(undef, (U_iszero ? 0 : xh.B))
    cis_a₂U = similar(cis_a₁U)
    cis_2a₁U = similar(cis_a₁U)
    if !U_iszero
        cis_a₁𝑈(x, y) = cis(a1 * (xh.𝑈[1, 1](x, y) - im*xh.Γ[1]/2))
        sample!(cis_a₁U, cis_a₁𝑈, xh.ft.xs)
        cis_a₂𝑈(x, y) = cis(a2 * (xh.𝑈[1, 1](x, y) - im*xh.Γ[1]/2))
        sample!(cis_a₂U, cis_a₂𝑈, xh.ft.xs)
        cis_2a₁𝑈(x, y) = cis(2a1 * (xh.𝑈[1, 1](x, y) - im*xh.Γ[1]/2))
        sample!(cis_2a₁U, cis_2a₁𝑈, xh.ft.xs)
    end

    function apply_exp_bL!(exp_bL)
        exp_pˣ²₁, exp_pˣ²₂, exp_pʸ²₁, exp_pʸ²₂ = exp_bL
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ²₁, plan_forward_x, plan_backward_x)
        @. u *= cis_Λˣ_Λʸ
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pʸ²₁, plan_forward_y, plan_backward_y)
        @. u *= conj(cis_Λˣ_Λʸ)
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ²₂, plan_forward_x, plan_backward_x)
        @. u *= cis_Λˣ_Λʸ
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pʸ²₂, plan_forward_y, plan_backward_y)
        @. u *= conj(cis_Λˣ_Λʸ)
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ²₂, plan_forward_x, plan_backward_x)
        @. u *= cis_Λˣ_Λʸ
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pʸ²₁, plan_forward_y, plan_backward_y)
        @. u *= conj(cis_Λˣ_Λʸ)
        apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pˣ²₁, plan_forward_x, plan_backward_x)
        return
    end

    n_t = length(ts)
    nsave = 2
    ga₁ = g[1] * a1
    ga₂ = g[1] * a2
    g2a₁ = 2ga₁

    function apply_exp_aN!(ga, cis_aU)
        if U_iszero
            @. u *= cis(ga * abs2(u))
        else
            @. u *= cis(ga * abs2(u)) * cis_aU
        end
        return
    end

    ShowProgress && (progress = ProgressMeter.Progress(n_t-1))
    apply_exp_aN!(ga₁, cis_a₁U)
    !Λˣ_iszero && (@. u *= conj(cis_Λˣ))
    for it in 2:n_t
        apply_exp_bL!(exp_b₁L)
        apply_exp_aN!(ga₂, cis_a₂U)
        apply_exp_bL!(exp_b₂L)
        apply_exp_aN!(ga₂, cis_a₂U)
        apply_exp_bL!(exp_b₁L)

        if it == save_indices[nsave]
            !Λˣ_iszero && (@. u *= cis_Λˣ)
            apply_exp_aN!(ga₁, cis_a₁U)
            copy!(us[nsave], u)
            nsave += 1
            if it < n_t
                apply_exp_aN!(ga₁, cis_a₁U)
                !Λˣ_iszero && (@. u *= conj(cis_Λˣ))
            end
        else
            apply_exp_aN!(g2a₁, cis_2a₁U)
        end
        ShowProgress && ProgressMeter.next!(progress)
    end
    return GPESolution(ts[save_indices], us)
end

"""
Apply the exponential exp(𝑝ⁱ²) to the x-space state `u`, by transforming to p-space using the given FFT plans (and using uₚ as a buffer).
`u_grid` and `uₚ_grid` are the views reshaped into a rank-D tensor, in agreement with the plans.
Used during split-step integration with nonzero vector potential.
"""
function apply_exp_p²!(u_grid, uₚ, uₚ_grid, exp_pⁱ², plan_forward, plan_backward)
    mul!(uₚ_grid, plan_forward, u_grid)
    @. uₚ *= exp_pⁱ²
    mul!(u_grid, plan_backward, uₚ_grid)
    return
end

"""
Apply the exponential exp(𝐩²) to the x-space state `u`, by transforming to p-space using `FourierTransformerX` object `ft` (and using uₚ as a buffer).
`u_grid` and `uₚ_grid` are the views reshaped into a rank-D tensor (to avoid automatic reshaping in `transform!` every time).
Used during split-step integration with zero vector potential.
"""
function apply_exp_p²!(u_grid, uₚ, uₚ_grid, ft::FourierTransformerX, exp_p²)
    transform!(uₚ_grid, ft, u_grid; direction=:forward)
    uₚ .*= exp_p²
    transform!(u_grid, ft, uₚ_grid; direction=:backward, normalise=true)
    return
end
