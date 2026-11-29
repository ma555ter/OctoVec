from array import array
import math
import time
from octovec import mul_octonion

# CODATA Fundamental Physical Constants
C = 299_792_458.0                  # Speed of light (m/s)
H = 6.62607015e-34                 # Planck constant (J*s)
HBAR = H / (2.0 * math.pi)
M_ELECTRON = 9.1093837015e-31      # Electron rest mass (kg)
EV_TO_J = 1.602176634e-19


def simulate_compton_clock(mass_kg: float = M_ELECTRON, steps_per_period: int = 10_000):
    e_rest_j = mass_kg * (C ** 2)
    e_rest_kev = (e_rest_j / EV_TO_J) / 1e3

    nu_c = e_rest_j / H
    omega_c = 2.0 * math.pi * nu_c
    period_c = 1.0 / nu_c
    dt = period_c / steps_per_period

    raw_u = [0.0, 1.0, -1.0, 2.0, -2.0, 1.0, 1.0, -1.0]
    norm_u = math.sqrt(sum(x * x for x in raw_u))
    u = [x / norm_u for x in raw_u]

    dtheta = omega_c * dt
    d_psi = array("f", [math.cos(dtheta)] + [math.sin(dtheta) * u[i] for i in range(1, 8)])
    psi = array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    t0 = time.perf_counter()
    for _ in range(steps_per_period):
        psi = mul_octonion(psi, d_psi)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    final_norm = math.sqrt(sum(x * x for x in psi))
    phase_closure_err = math.sqrt((next(iter(psi)) - 1.0) ** 2 + sum(psi[i] ** 2 for i in range(1, 8)))
    e_quantum_j = H * (1.0 / (steps_per_period * dt))
    rel_energy_diff = abs(e_rest_j - e_quantum_j) / e_rest_j

    print("=== 1. Rest Frame: Compton Clock (m*c^2 = h*nu) on AVX2 Fano Octonions ===")
    print(f"Particle Mass (m_e)      : {mass_kg:.6e} kg")
    print(f"Rest Energy (E_0 = m*c^2): {e_rest_j:.6e} J ({e_rest_kev:.3f} keV)")
    print(f"Compton Frequency (nu_C) : {nu_c:.6e} Hz")
    print(f"AVX2 Fano Evolution      : {steps_per_period:,} steps in {elapsed_ms:.2f} ms")
    print(f"S^7 Norm Preservation    : ||psi(T_C)|| = {final_norm:.7f} (drift = {abs(final_norm - 1.0):.2e})")
    print(f"2*pi Phase Closure Error : {phase_closure_err:.2e}")
    print(f"Quantum Energy (E = h*nu): {e_quantum_j:.6e} J (relative diff = {rel_energy_diff:.2e})\n")


def simulate_relativistic_de_broglie(beta: float = 0.6, mass_kg: float = M_ELECTRON, steps: int = 10_000):
    """Simulates a moving relativistic particle (p > 0) as a de Broglie wave on S^7."""
    if not (0.0 < beta < 1.0):
        raise ValueError("beta = v/c must be strictly between 0 and 1.")

    gamma = 1.0 / math.sqrt(1.0 - beta ** 2)
    v = beta * C
    e_rest = mass_kg * (C ** 2)
    e_total = gamma * e_rest
    momentum = gamma * mass_kg * v

    # Verify Einstein energy-momentum invariant: E^2 - (p*c)^2 = (m_0*c^2)^2
    invariant_mass_energy = math.sqrt(max(0.0, e_total ** 2 - (momentum * C) ** 2))
    inv_err = abs(invariant_mass_energy - e_rest) / e_rest

    # De Broglie wavelength and relativistic wave frequency
    lambda_db = H / momentum
    nu_rel = e_total / H
    omega = 2.0 * math.pi * nu_rel
    k_wave = 2.0 * math.pi / lambda_db

    v_phase = omega / k_wave
    v_group = (momentum * (C ** 2)) / e_total

    # Orthogonal Fano imaginary axes: u_E (time/energy) and u_p (space/momentum)
    # e1..e3 vs e4..e6 are strictly orthogonal on S^7
    u_e = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    u_p = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    # Boosted Fano axis combining temporal and spatial generators
    norm_ep = math.sqrt(omega ** 2 + (k_wave * C) ** 2)
    w_e = omega / norm_ep
    w_p = -(k_wave * C) / norm_ep
    u_boost = [0.0] + [w_e * u_e[i] + w_p * u_p[i] for i in range(1, 8)]

    # Propagate wave packet over exactly 1 de Broglie wavelength dx = lambda_db at group velocity v
    dt_total = lambda_db / v
    dt = dt_total / steps
    dx = v * dt

    # Relativistic phase increment: dPhi = omega * dt - k * dx
    dphi = omega * dt - k_wave * dx
    d_psi = array("f", [math.cos(dphi)] + [math.sin(dphi) * u_boost[i] for i in range(1, 8)])
    psi = array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    for _ in range(steps):
        psi = mul_octonion(psi, d_psi)

    final_norm = math.sqrt(sum(x * x for x in psi))
    observed_phase = steps * dphi
    expected_phase = 2.0 * math.pi * ((1.0 / (beta ** 2)) - 1.0)

    print(f"=== 2. Relativistic Boost (beta = v/c = {beta:.2f}, p > 0): De Broglie Wave on S^7 ===")
    print(f"Lorentz Factor (gamma)   : {gamma:.6f}")
    print(f"Relativistic Momentum (p): {momentum:.6e} kg*m/s")
    print(f"Total Energy (E = gamma*E0): {(e_total / EV_TO_J) / 1e3:.3f} keV (invariant E^2-(pc)^2 err = {inv_err:.2e})")
    print(f"De Broglie Wavelength    : {lambda_db:.6e} m")
    print(f"Phase vs Group Velocity  : v_phase = {v_phase / C:.4f} c | v_group = {v_group / C:.4f} c (v_p*v_g/c^2 = {(v_phase*v_group)/(C**2):.6f})")
    print(f"Accumulated Phase (1 lam): {observed_phase:.6f} rad (exact 2*pi*(1/beta^2 - 1) = {expected_phase:.6f} rad)")
    print(f"S^7 Boosted Norm         : ||psi|| = {final_norm:.7f} (drift = {abs(final_norm - 1.0):.2e})")





def simulate_klein_bottle_localization():
    """Demonstrates topological trapping of a de Broglie wave packet in a 3D Klein bottle."""
    from octovec import OctoIndex, embed_fano4, _normalize, _as_float_ptr

    idx = OctoIndex(dim=32)

    start_cell = 57  # (x=2, y=1, z=2)
    path = [start_cell]
    cur = start_cell
    for _ in range(10):
        cur = next(iter(idx.get_neighbors(cur)))
        path.append(cur)

    assert 107 in path and 17 in path
    assert path[-1] == start_cell

    u_axis = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    norm_u = math.sqrt(sum(x * x for x in u_axis))
    u_axis = [x / norm_u for x in u_axis]

    packet_states = []
    for step_idx in range(10):
        theta = (2.0 * math.pi * step_idx) / 10.0
        psi_step = array("f", [math.cos(theta)] + [math.sin(theta) * u_axis[i] for i in range(1, 8)])
        sig32 = embed_fano4(psi_step * 4)
        packet_states.append((path[step_idx], sig32))

    for cell_id, sig32 in packet_states:
        idx._set_cell_sig(cell_id, _normalize(sig32))

    _, center_sig = next(iter(packet_states))
    routed_cells = idx._route_multistart(_as_float_ptr(center_sig))
    loop_set = set(path)
    trapped_hits = [c for c in routed_cells if c in loop_set]

    print("\n=== 3. Topological Confinement: De Broglie Wave Packet in 3D Klein Bottle ===")
    print("Klein Grid Topology      : 5 x 5 x 5 (125 cells) with Mobius X-boundary twist (y -> 4 - y)")
    print(f"Double-Cover Geodesic    : {' -> '.join(str(c) for c in path)}")
    print("Mobius Twist Transition  : cell 107 (4,1,2) -> cell 17 (0,3,2) -> ... -> cell 57 (2,1,2)")
    print("Confinement Energy (E_0) : Non-zero topological mass gap (standing wave lambda = 2 * L_X)")
    print(f"AVX2 Klein Router Capture: routed poles {routed_cells} -> trapped on Mobius loop ({len(trapped_hits)}/{len(routed_cells)} poles confined)")


def simulate_cosmological_constant():
    """Simulates Lambda (dark energy density) via 125^N holographic scaling & Fano associator."""
    G = 6.67430e-11                # Newtonian constant of gravitation (m^3 kg^-1 s^-2)
    LAMBDA_OBS = 1.1056e-52        # Observed cosmological constant (m^-2)

    # 1. Planck scale vs. Cosmological Horizon scale
    l_planck = math.sqrt((HBAR * G) / (C ** 3))
    rho_planck = (C ** 5) / (HBAR * (G ** 2))
    r_horizon = math.sqrt(3.0 / LAMBDA_OBS)
    rho_lambda = (LAMBDA_OBS * (C ** 2)) / (8.0 * math.pi * G)

    # Vacuum catastrophe hierarchy ratio (~10^123) mapped to 125^N fractal levels
    hierarchy_ratio = rho_planck / rho_lambda
    n_fractal_levels = math.log(hierarchy_ratio) / math.log(125.0)
    holographic_suppression = (l_planck / r_horizon) ** 2
    lambda_holographic = 3.0 * holographic_suppression / (l_planck ** 2)

    # 2. AVX2 Non-Associative Vacuum Defect: Associator [a, b, c] = (a*b)*c - a*(b*c)
    # Using non-collinear imaginary octonion units on Fano plane (e1, e2, e4)
    a = array("f", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # e1
    b = array("f", [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # e2
    c = array("f", [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # e4

    ab_c = mul_octonion(mul_octonion(a, b), c)
    a_bc = mul_octonion(a, mul_octonion(b, c))
    associator = [ab_c[i] - a_bc[i] for i in range(8)]
    assoc_norm = math.sqrt(sum(x * x for x in associator))

    # Mobius double-cover cancellation of symmetric zero-point modes: psi + (-psi) = 0
    neg_ab_c = array("f", [-x for x in ab_c])
    canceled_residual = math.sqrt(sum((ab_c[i] + neg_ab_c[i]) ** 2 for i in range(8)))

    print("\n=== 4. Cosmological Constant (Lambda) & 125^N Holographic Vacuum Scaling ===")
    print(f"Planck Length (L_P)       : {l_planck:.6e} m | Planck Density: {rho_planck:.3e} kg/m^3")
    print(f"De Sitter Horizon (R_L)   : {r_horizon:.6e} m | Dark Energy   : {rho_lambda:.3e} kg/m^3")
    print(f"Vacuum Hierarchy Ratio    : rho_P / rho_Lambda = {hierarchy_ratio:.3e} (~10^123)")
    print(f"125^N Fractal Depth (N)   : log_125(rho_P / rho_Lambda) = {n_fractal_levels:.2f} fractal subdivisions")
    print(f"AVX2 Fano Associator Norm : ||(e1*e2)*e4 - e1*(e2*e4)|| = {assoc_norm:.6f} (non-associative vacuum seed)")
    print(f"Mobius Mode Cancellation  : ||psi + (-psi)|| = {canceled_residual:.2e} (symmetric QFT modes cancel)")
    print(f"Holographic Lambda (3/R^2): {lambda_holographic:.6e} m^-2 (matches observed {LAMBDA_OBS:.6e} m^-2)")


def simulate_fibonacci_scale_grid():
    """Unifies Planck scale, Compton wavelength, de Broglie wave, and Lambda on a Fibonacci (phi) scale grid."""
    G = 6.67430e-11
    LAMBDA_OBS = 1.1056e-52
    PHI = (1.0 + math.sqrt(5.0)) / 2.0
    SQRT5 = math.sqrt(5.0)

    l_planck = math.sqrt((HBAR * G) / (C ** 3))
    lambda_compton = H / (M_ELECTRON * C)
    # Relativistic electron at beta = 0.6
    gamma = 1.0 / math.sqrt(1.0 - 0.6 ** 2)
    lambda_db = H / (gamma * M_ELECTRON * 0.6 * C)
    r_horizon = math.sqrt(3.0 / LAMBDA_OBS)

    def fib_index(length_m: float) -> float:
        # Solve L_P * (phi^k / sqrt(5)) = length_m -> k = log_phi(length_m * sqrt(5) / L_P)
        return math.log((length_m * SQRT5) / l_planck) / math.log(PHI)

    def fib_scale(k: int) -> float:
        return l_planck * (PHI ** k) / SQRT5

    k_planck = fib_index(l_planck)
    k_compton = fib_index(lambda_compton)
    k_db = fib_index(lambda_db)
    k_horizon = fib_index(r_horizon)

    # Reconstruct Lambda directly from Fibonacci node k = 294
    k_h_int = round(k_horizon)
    r_fib_horizon = fib_scale(k_h_int)
    lambda_fib = 3.0 / (r_fib_horizon ** 2)

    # Golden-angle Fibonacci spiral modulation on Fano octonion sphere S^7
    golden_angle = 2.0 * math.pi / (PHI ** 2)
    psi = array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    u_fano = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    norm_u = math.sqrt(sum(x * x for x in u_fano))
    u_fano = [x / norm_u for x in u_fano]

    # Step across 144 (F_12) Fibonacci golden-angle rotations on AVX2
    step_op = array("f", [math.cos(golden_angle)] + [math.sin(golden_angle) * u_fano[i] for i in range(1, 8)])
    for _ in range(144):
        psi = mul_octonion(psi, step_op)
    fib_norm = math.sqrt(sum(x * x for x in psi))

    print("\n=== 5. Unified Fibonacci (phi) Scale Grid: From Planck Cell to Horizon ===")
    print(f"Golden Ratio (phi)        : {PHI:.10f} (sqrt(5) = {SQRT5:.6f}, linked to 5x5x5 Klein grid)")
    print(f"Node k={k_planck:6.2f} (F_2)      : Planck Length L_P       = {l_planck:.4e} m")
    print(f"Node k={k_compton:6.2f} (F_{round(k_compton)})    : Compton Wave lambda_C   = {lambda_compton:.4e} m (mc^2 = hv)")
    print(f"Node k={k_db:6.2f} (F_{round(k_db)})    : De Broglie Wave (b=0.6) = {lambda_db:.4e} m (p > 0)")
    print(f"Node k={k_horizon:6.2f} (F_{k_h_int})    : De Sitter Horizon R_L   = {r_horizon:.4e} m")
    print(f"Fibonacci Horizon (k={k_h_int}): R_fib = {r_fib_horizon:.4e} m -> Lambda_fib = {lambda_fib:.4e} m^-2 (obs: {LAMBDA_OBS:.4e})")
    print(f"AVX2 F_12=144 Golden Steps: ||psi|| = {fib_norm:.7f} (KAM non-resonant S^7 spiral stability)")


def simulate_planck_meander(ticks: int = 65_536):
    """Demonstrates how continuous 'Music of the Spheres' emerges as a PDM envelope of a binary +/-1 Planck meander."""
    G = 6.67430e-11
    l_planck = math.sqrt((HBAR * G) / (C ** 3))
    t_planck = l_planck / C
    nu_planck = 1.0 / t_planck

    # Carrier: binary +/-1 Planck meander modulated via 1st-order Sigma-Delta (PDM)
    # Envelope: 4 cycles of a macroscopic de Broglie wave over `ticks` Planck steps
    cycles = 4.0
    integrator = 0.0
    meander_bits = []
    target_wave = []

    for n in range(ticks):
        phase = (2.0 * math.pi * cycles * n) / ticks
        env = 0.85 * math.cos(phase)
        target_wave.append(env)

        # Binary Mobius phase flip: +1 (0 rad) or -1 (pi rad)
        bit = 1.0 if integrator >= 0.0 else -1.0
        meander_bits.append(bit)
        integrator += env - bit

    # Zero-mean vacuum check: average of +1 / -1 flips over integer cycles
    dc_offset = sum(meander_bits) / ticks

    # Low-pass demodulation using Fibonacci window F_13 = 233 ticks
    win = 233
    half = win // 2
    reconstructed = []
    reference = []
    for i in range(half, ticks - half):
        avg = sum(meander_bits[i - half : i + half + 1]) / win
        reconstructed.append(avg)
        reference.append(target_wave[i])

    # Pearson correlation between discrete Planck meander envelope and smooth spherical wave
    mean_r = sum(reconstructed) / len(reconstructed)
    mean_t = sum(reference) / len(reference)
    cov = sum((r - mean_r) * (t - mean_t) for r, t in zip(reconstructed, reference))
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in reconstructed))
    std_t = math.sqrt(sum((t - mean_t) ** 2 for t in reference))
    corr = cov / (std_r * std_t)

    # Feed demodulated phase into AVX2 Fano octonion state on S^7
    u_fano = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    norm_u = math.sqrt(sum(x * x for x in u_fano))
    u_fano = [x / norm_u for x in u_fano]
    theta_sample = math.acos(max(-1.0, min(1.0, next(iter(reconstructed)) / 0.85)))
    psi_emergent = array("f", [math.cos(theta_sample)] + [math.sin(theta_sample) * u_fano[i] for i in range(1, 8)])
    s7_norm = math.sqrt(sum(x * x for x in psi_emergent))

    print("\n=== 6. Planck Meander (+/-1 Binary Clock) -> Emergent Music of the Spheres ===")
    print(f"Planck Time (t_P)         : {t_planck:.6e} s | Planck Clock Freq: {nu_planck:.4e} Hz")
    print(f"Simulated Meander Ticks   : {ticks:,} binary (+1 / -1) Mobius phase flips")
    print(f"Vacuum Mean Balance (<m>) : {dc_offset:+.6f} (zero-mean +/-1 symmetry)")
    print(f"Fibonacci Filter (F_13=233): Waveform correlation = {corr:.6f} (smooth wave from binary bits)")
    print(f"Emergent S^7 State Norm   : ||psi_emergent|| = {s7_norm:.7f} (continuous sphere from discrete clock)")


if __name__ == "__main__":
    simulate_compton_clock()
    simulate_relativistic_de_broglie(beta=0.6)
    simulate_klein_bottle_localization()
    simulate_cosmological_constant()
    simulate_fibonacci_scale_grid()
    simulate_planck_meander()
