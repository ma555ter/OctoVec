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


if __name__ == "__main__":
    simulate_compton_clock()
    simulate_relativistic_de_broglie(beta=0.6)
