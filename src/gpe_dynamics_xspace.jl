"""
Convenience caller for the 1-component case, where:
    * `ψ₀` is an analytic function or an array representing the sampled function
    * `g` is a number
    * `𝛬` is a `Vector` of integrals of `𝐴`
"""
function propagate(xh::XSpaceHamiltonian{R}, ψ₀::Union{Function, AbstractArray{<:Number}}, g::R, 𝛬::AbstractVector{<:Function}=fill(zero, size(xh.L));
                   T_max::R, dt::R, itime::Bool=false,
                   solver=(itime ? ODE_EXP.LawsonEuler(;krylov=true, m=5) : ODE_EXP.ETDRK4(;krylov=true, m=5)),
                   nsaves::Integer=0, showprogress::Val=Val(false)) where R
    propagate(xh, [ψ₀], [g;;], reshape(𝛬, (1, length(xh.L))); T_max, dt, itime, solver, nsaves, showprogress) # rehspae 𝛬 into a matrix to match the shape of `xh.A`
end

"""
Propagate the time-dependent Schrödinger or Gross-Pitaevskii (with nonlinearity matrix `g`) equation (SE and GPE, respectively) for the initial wave function `ψ₀`.
`ψ₀` can be:
    1. A vector of x-space analytic functions (one for each component);
    2. A vector of etiher D-dimensional arrays or flattened vectors, one for each component, representing sampled x-space functions.
    3. An x-space flattened vector, such as one obtained during diagonalisation. This is the format using throughout the solving; inputs of types 1 and 2 are converted to this type.
Set `itime=true` for imaginary time propagation.
Two solving methods are supported:
    1. Split-step method (below, 𝐿 = 𝑟(𝐩 - 𝐀)² and 𝑁 = 𝑟(𝑈 + 𝑔|𝜓|²𝜓), with 𝑟 = -1 for imaginary time and 𝑟 = -i for real time; ℎ is the time step):
        * imaginary time: 1st order Lie, split as exp(ℎ𝑁)exp(ℎ𝐿).
          `:lie` (recommended) uses the value of |𝜓|² frozen at each substep when applying exp(ℎ𝑁).
          `:_lie` uses the exact solution of 𝜕ₜ𝜓 = 𝑁𝜓 as in https://doi.org/10.1137/S1064827503422956.
        * real time: 2nd order Strang or 4th order Yoshida:
          `:strang2`  splits in the order 𝑁/2|𝐿|𝑁/2
          `:_strang2` splits in the order 𝐿/2|𝑁|𝐿/2 -- slightly slower than `:strang2` for large `nsaves`, but ~2x smaller energy drift
          `:yoshida4` splits in the order 𝑎₁𝐿|𝑏₁𝑁|𝑎₂𝐿|𝑏₂𝑁|𝑎₂𝐿|𝑏₁𝑁|𝑎₁𝐿
       If a vector potential is present, then pass the matrix `𝛬` of gauge-phase functions satisfying 𝜕ⁱ𝛬ⁱ = 𝐴ⁱ.
       Passing `showprogress=Val(true)` will show the progress bar during propagation.
       For the split-step methods, the value of `xh.symmetrize_pA` does not matter.
       The returned object `sol` is a simple struct containing saved time moments in `sol.t` and saved flattened states in `sol.u`.
    2. Exponential integration. In this case, `solver` is a DifferentialEquations.jl Semilinear Split ODE Solvers from https://docs.sciml.ai/DiffEqDocs/stable/solvers/split_ode_solve/, with Krylov necessarily enabled.
       Returns a DifferentialEquations.jl solution object.
For imaginary-time GPE, the default is `LawsonEuler(;krylov=true, m=5)`, which is first order (and hence fast), but is sufficient when the time step is small.
`nsaves` ≥ 0 shows how many intermediate solutions to save in addition to intial and final.
For real-time GPE, the default is `ETDRK4(;krylov=true, m=5)`; lower order variants can also be used for quick results. `HochOst4` seems to conserve the energy even better, but is a bit slower.
"""
function propagate(xh::XSpaceHamiltonian{R, T}, ψ₀::Union{AbstractVector{<:Function}, AbstractVector{<:Number}, AbstractVector{<:AbstractArray{<:Number}}}, g::AbstractMatrix{R}, 𝛬::AbstractMatrix{<:Function}=fill(zero, size(xh.A));
                   T_max::R, dt::R, itime::Bool=false,
                   solver=(itime ? ODE_EXP.LawsonEuler(;krylov=true, m=5) : ODE_EXP.ETDRK4(;krylov=true, m=5)),
                   nsaves::Integer=0, showprogress::Val=Val(false)) where {R, T}
    T_max ≥ dt || throw(ArgumentError("`T_max < dt` is not allowed")) 
    nsaves ≥ 0 || throw(ArgumentError("`nsaves < 0` is not allowed")) 
    if solver isa Symbol
        xh.nc == 1 || throw(ArgumentError("split-step propagation currently supports only one component."))
        if any(!isempty, xh.A) # 𝐀 is present
            any(==(zero), 𝛬[findall(!isempty, xh.A)]) && throw(ArgumentError("when using split-step, each nonzero 𝐴ⁱ must have a matching nonzero 𝛬ⁱ."))
            if itime
                solver == :lie1 || throw(ArgumentError("when vector potential is present and propagating in imaginary time, `solver` must be `:lie1` or a DifferentialEquations.jl solver."))
            else
                solver in (:strang2, :yoshida4) ||
                throw(ArgumentError("when vector potential is present and propagating in real time, `solver` must be `:strang2`, `:yoshida4`, or a DifferentialEquations.jl solver."))
            end
        else
            if itime
                solver in (:lie1, :_lie1) || throw(ArgumentError("when no vector potential is present and propagating in imaginary time, `solver` must be `:lie1`, `:_lie1`, or a DifferentialEquations.jl solver."))
            else
                solver in (:strang2, :_strang2, :yoshida4) ||
                throw(ArgumentError("when no vector potential is present and propagating in real time, `solver` must be `:strang2`, `:yoshida4`, or a DifferentialEquations.jl solver.")) 
            end
        end
    end
    
    (;xlims, B, nc, ft) = xh

    # determine if equation is real (in x-space)
    eq_isreal = solver isa Symbol && xh.basis == :cis ? false : # for split-step, if basis is cis, then we always assume the equation is complex for simplicity. This way we omit the possible optimisation for the case when initial state is real and there's no 𝐀 and doing itime. That would require copying the real state to a complex vector before and after FFT.
                itime && T <: Real # below `eq_isreal` might change if initial state is complex

    # prepare the input wf
    if ψ₀ isa AbstractVector{<:Number} # `ψ₀` is already a flattened vector, but we might need to copy it into a complex array
        ψ₀_isreal = eltype(ψ₀) <: Real
        eq_isreal &= ψ₀_isreal
        ψ_input = ψ₀_isreal && !eq_isreal ? complex(ψ₀) : # if the passed initial is real but equation is not, then make a complex copy
                  solver isa Symbol ? copy(ψ₀) : ψ₀ # otherwise, make a copy if doing split-step (will be mutating `ψ_input` during propagation), or make a reference if using DifferentialEquations
    elseif ψ₀ isa AbstractVector{<:AbstractArray{<:Number}} # then need to flatten each and put into a contiguous array
        ψ₀_arereal = all(eltype(ψ) <: Real for ψ in ψ₀)
        eq_isreal &= ψ₀_arereal
        ψ_input = Vector{eq_isreal ? R : Complex{R}}(undef, nc*B)
        for c in 1:nc
            copyto!(ψ_input, (c-1)B+1, ψ₀[c], 1, B) # copy `B` (= all) elements of `ψ₀[c]`, starting at 1st, to `ψ_input`, starting at element (c-1)B+1. `ψ₀[c]` might be D-dimensional, but `copyto!` automatically flattens it (i.e. treats it as a contiguous vector)
        end
    else # `ψ₀` a vector of analytic functions
        ψ₀_arereal = [ ψ([xlims[i][1] for i in eachindex(xlims)]...) isa Real for ψ in ψ₀ ]
        eq_isreal &= all(ψ₀_arereal)
        ψ_input = Vector{eq_isreal ? R : Complex{R}}(undef, nc*B)
        for c in 1:nc
            @views sample!(ψ_input[(c-1)B+1:c*B], ψ₀[c], ft.xs)
        end
    end

    if solver isa Symbol # split-step branch. `ψ_input` is a copy of `ψ₀`, and it will be mutated
        return split_step!(xh, ψ_input, g, 𝛬; T_max, dt, itime, nsaves, solver, showprogress)
    end

    # The equation i∂ₜ𝜓 = 𝐻𝜓 + 𝑔|𝜓|²𝜓 is coded as ∂ₜ𝜓 = -i𝐻𝜓 -i𝑔|𝜓|²𝜓.
    # In imaginary time, the equation is ∂ₜ𝜓 = -𝐻𝜓 -𝑔|𝜓|²𝜓. The factor multiplying 𝐻 and 𝑔 is called here `rhs_factor`
    rhs_factor = itime ? -1.0 : -1.0im

    # Initialise the coupling matrix and problem parameters.
    # The split problem passes one shared parameter tuple to both the linear operator (`FunctionOperator`) and nonlinear part (encoded in `prob`).
    if nc == 1
        g_input = rhs_factor * g[1] # make a scalar `g_input`
        params = (g_input, xh, rhs_factor)
    else
        # if all 𝑔ᵢⱼ are equal, then make `g_input` a scalar; a specialisation of `u∑gu²_complex!` exists for this case
        g_input = allequal(g) ? rhs_factor * g[1] : rhs_factor .* g
        # initialise required buffers
        ∑gu² = Vector{itime ? R : Complex{R}}(undef, B) # for real-time GPE, 𝑔 is complex because it contains `im`, so then must initialise as complex
        u² = [Vector{R}(undef, B) for _ in 1:nc] # each element will contain a vector of abs2 values, so guaranteed to be real
        params = (g_input, xh, rhs_factor, u², ∑gu²)
    end

    # initialise the problem
    tspan = (zero(R), T_max)
    xh_op = SciMLOperators.FunctionOperator(XSpaceHamiltonianGPE!, similar(ψ_input); u=ψ_input, p=params, isconstant=true, ishermitian=(itime && xh.ishermitian), islinear=true)

    prob = ODE.SplitODEProblem(xh_op, (nc == 1 ? gpe_1comp! : gpe!), ψ_input, tspan, params) # use sepcialisation `ODEProblem{true, SciMLBase.FullSpecialize}` for production!
    
    if itime
        # prepare the callback that renormalises wf at every step
        condition = Returns(true) # condition is checked at the end of each time step; we want this to be always true
        cb = ODE.DiscreteCallback(condition, affect_xspace!) # will save every step before and after the callback (`save_positions=(true, true)`); docs say this is mandatory when change of `u` is discontinuous
        sol = ODE.solve(prob, solver; callback=cb, save_everystep=false, save_start=true, dt)
        normalize!(sol.u[end], xh)
        return sol
    else
        # when `saveat` is set, saving happens at points `tspan[1]:saveat:tspan[2]`
        saveat = nsaves == 0 ? T_max+1 : (tspan[2] - tspan[1]) / nsaves
        return ODE.solve(prob, solver; save_everystep=false, save_start=true, dt, saveat)
    end
end

"""
Helper function for wrapping `XSpaceHamiltonian` as a SciMLOperator, representing the action |𝑤⟩ = 𝑎𝐻|𝑣⟩ during GPE solving.
`params[1]` containg GPE `g` matrix and is not used here (but passed to ODE problem).
`params[2]` contains a `XSpaceHamiltonian` object.
`params[3]` contains the number 𝑎, which is -1 for imaginary time problem, and `-im` for usual real-time propagation.
"""
function XSpaceHamiltonianGPE!(w, v, u, params, t)
    _, xh, rhs_factor = params
    mul!(w, xh, v)
    w .*= rhs_factor
    return
end

function affect_xspace!(integrator)
    xh = integrator.p[2]
    normalize!(integrator.u, xh)
    return
end

"""
Update the 𝑢′ vector of the nonlinear part of the 1-component GPE
    𝑢′ = 𝑔|𝑢|²𝑢
The 𝑔 must contain `im` (for real-time propagation) and the proper sign.
"""
function gpe_1comp!(du, u, params, t)
    g = params[1]
    @. du = g * abs2(u) * u
    return
end

"""
Update the 𝑢′ vector of the nonlinear part of the GPE
    𝑢′ᵢ = 𝑢ᵢ∑ⱼ𝑔ᵢⱼ|𝑢ⱼ|²
Here 𝑔ᵢⱼ's must contain `im` (for real-time propagation) and the proper sign.
"""
function gpe!(du, u, params, t)
    g, xh, _, u², ∑gu² = params
    (;B, nc) = xh
    # for each `i`th component, calculate |𝑢ᵢ|² and store in `u²`
    for i in 1:nc
        @views @. u²[i] = abs2(u[(i-1)B+1:i*B])
    end
    # for each `i`th component, calculate 𝑢ᵢ∑ⱼ𝑔ᵢⱼ|𝑢ⱼ|² storing the result in the appropriate block of `du`.
    u∑gu²!(du, u, u², ∑gu², g, nc, B) # if all 𝑔ᵢⱼ are equal, then `g` is a number, and a special method will be called.
    return
end

"""
For each `i`th component, calculate 𝑢ᵢ∑ⱼ𝑔ᵢⱼ|𝑢ⱼ|² and store the result in the 𝑖th block of `du`.
"""
function u∑gu²!(du, u, u², ∑gu², g::AbstractMatrix{<:Number}, nc, B)
    @views for i in 1:nc
        @. ∑gu² = g[i, 1] * u²[1] # better to check whether `g[i, 1]` is zero and fill with zeros?
        for j in 2:nc
            g[i, j] == 0 && continue
            @. ∑gu² += g[i, j] * u²[j]
        end
        @. du[(i-1)B+1:i*B] = u[(i-1)B+1:i*B] * ∑gu²
    end
    return
end

"""
Calculate 𝑔∑ⱼ|𝑢ⱼ|² and multiply by each 𝑖th block of `u`, storing the result in the 𝑖th block of `du`. Here `g` is the same for all components and is a number.
"""
function u∑gu²!(du, u, u², ∑gu², g::Number, nc, B) # `∑gu²` is not used but kept for compatibility with the other method
    # accumulate ∑ⱼ|𝑢ⱼ|² in `u²[1]`
    for j in 2:nc
        @turbo u²[1] .+= u²[j]
    end
    u²[1] .*= g
    for i in 1:nc
        @views @. du[(i-1)B+1:i*B] = u[(i-1)B+1:i*B] * u²[1]
    end
    return
end
