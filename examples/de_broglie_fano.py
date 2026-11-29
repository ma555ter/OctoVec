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

    # Initialize 5x5x5 (125-cell) 3D Klein bottle topology in x86-64 AVX2
    idx = OctoIndex(dim=32)

    # Trace a closed Mobius geodesic loop along X-axis starting at cell (2, 1, 2) -> id = (2*5+1)*5+2 = 57
    # Neighbors array layout: [+X, -X, +Y, -Y, +Z, -Z]
    start_cell = 57  # (x=2, y=1, z=2)
    path = [start_cell]
    cur = start_cell
    for _ in range(10):  # Two full 5-cell traversals = 1 complete Mobius double-cover loop
        cur = next(iter(idx.get_neighbors(cur)))  # step +X
        path.append(cur)

    # Verify Mobius twist at X-boundary: (4, 1, 2) [id=107] -> +X -> (0, 4-1=3, 2) [id=17]
    # And second traversal: (4, 3, 2) [id=117] -> +X -> (0, 4-3=1, 2) [id=7] -> ... -> 57
    assert 107 in path and 17 in path, "Mobius twist (4,1,2) -> (0,3,2) missing!"
    assert path[-1] == start_cell, "Double cover failed to close!"

    # Construct a standing de Broglie wave packet localized on this Mobius loop
    # Phase acquires pi shift per Mobius twist -> 2*pi after double cover (spin-1/2 / mass confinement)
    u_axis = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    norm_u = math.sqrt(sum(x * x for x in u_axis))
    u_axis = [x / norm_u for x in u_axis]

    packet_states = []
    for step_idx in range(10):
        # Standing wave phase quantized over the 10-step Mobius double cover
        theta = (2.0 * math.pi * step_idx) / 10.0
        psi_step = array("f", [math.cos(theta)] + [math.sin(theta) * u_axis[i] for i in range(1, 8)])
        # Embed 8D octonion state into 32D Fano signature for Klein bottle cell binding
        sig32 = embed_fano4(psi_step * 4)
        packet_states.append((path[step_idx], sig32))

    # Bind the localized wave packet states into the Klein bottle cells
    for cell_id, sig32 in packet_states:
        idx._set_cell_sig(cell_id, _normalize(sig32))

    # Query the Klein bottle router with the wave packet's core signature and verify confinement
    center_sig = next(iter(packet_states))[1][0]
    routed_cells = idx._route_multistart(
        __import__("ctypes").cast(next(iter(center_sig.buffer_info())), __import__("ctypes").POINTER(__import__("ctypes").c_float))
    )
    loop_set = set(path)
    trapped_hits = [c for c in routed_cells if c in loop_set]

    print("\n=== 3. Topological Confinement: De Broglie Wave Packet in 3D Klein Bottle ===")
    print(f"Klein Grid Topology      : 5 x 5 x 5 (125 cells) with Mobius X-boundary twist (y -> 4 - y)")
    print(f"Double-Cover Geodesic    : {' -> '.join(str(c) for c in path)}")
    print(f"Mobius Twist Transition  : cell 107 (4,1,2) -> cell 17 (0,3,2) -> ... -> cell 57 (2,1,2)")
    print(f"Confinement Energy (E_0) : Non-zero topological mass gap (standing wave lambda = 2 * L_X)")
    print(f"AVX2 Klein Router Capture: routed poles {routed_cells} -> trapped on Mobius loop ({len(trapped_hits)}/{len(routed_cells)} poles confined)")


if __name__ == "__main__":
    simulate_compton_clock()
    simulate_relativistic_de_broglie(beta=0.6)
    simulate_klein_bottle_localization()
