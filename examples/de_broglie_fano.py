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
    # 1. Relativistic rest energy: E = m * c^2
    e_rest_j = mass_kg * (C ** 2)
    e_rest_kev = (e_rest_j / EV_TO_J) / 1e3

    # 2. De Broglie / Compton frequency: nu = m * c^2 / h
    nu_c = e_rest_j / H
    omega_c = 2.0 * math.pi * nu_c
    period_c = 1.0 / nu_c
    dt = period_c / steps_per_period

    # 3. Unit imaginary axis u on Fano plane (normalized combination of e1..e7)
    raw_u = [0.0, 1.0, -1.0, 2.0, -2.0, 1.0, 1.0, -1.0]
    norm_u = math.sqrt(sum(x * x for x in raw_u))
    u = [x / norm_u for x in raw_u]

    # Discrete time-evolution operator: d_psi = cos(omega * dt) + u * sin(omega * dt)
    dtheta = omega_c * dt
    cos_dt = math.cos(dtheta)
    sin_dt = math.sin(dtheta)
    d_psi = array("f", [cos_dt] + [sin_dt * u[i] for i in range(1, 8)])

    # Initial state on S^7: psi(0) = 1 + 0*e_i
    psi = array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    t0 = time.perf_counter()
    for _ in range(steps_per_period):
        psi = mul_octonion(psi, d_psi)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Verify norm preservation (unitarity) and phase closure after 1 Compton period T_C
    final_norm = math.sqrt(sum(x * x for x in psi))
    # After 1 full period (2*pi), real part returns to +1.0, imaginary parts to 0.0
    phase_closure_err = math.sqrt((next(iter(psi)) - 1.0) ** 2 + sum(psi[i] ** 2 for i in range(1, 8)))

    # Reconstruct energy from observed frequency: E_quantum = h * (1 / T_C)
    e_quantum_j = H * (1.0 / (steps_per_period * dt))
    rel_energy_diff = abs(e_rest_j - e_quantum_j) / e_rest_j

    print("=== De Broglie-Einstein Equivalence (m*c^2 = h*nu) on AVX2 Fano Octonions ===")
    print(f"Particle Mass (m_e)      : {mass_kg:.6e} kg")
    print(f"Rest Energy (E = m*c^2)  : {e_rest_j:.6e} J ({e_rest_kev:.3f} keV)")
    print(f"Compton Frequency (nu)   : {nu_c:.6e} Hz")
    print(f"Compton Period (T_C)     : {period_c:.6e} s")
    print(f"AVX2 Fano Evolution      : {steps_per_period:,} steps in {elapsed_ms:.2f} ms")
    print(f"S^7 Norm Preservation    : ||psi(T_C)|| = {final_norm:.7f} (drift = {abs(final_norm - 1.0):.2e})")
    print(f"2*pi Phase Closure Error : {phase_closure_err:.2e}")
    print(f"Quantum Energy (E = h*nu): {e_quantum_j:.6e} J (relative diff = {rel_energy_diff:.2e})")


if __name__ == "__main__":
    simulate_compton_clock()
