from array import array
import math
import time
from octovec import mul_octonion


def triode_anode_current(u_g: float, u_a: float, mu: float = 20.0, perveance_k: float = 1.8e-4) -> float:
    """Child-Langmuir 3/2 power law for a vacuum triode."""
    u_eff = u_g + (u_a / mu)
    if u_eff <= 0.0:
        return 0.0
    return perveance_k * (u_eff ** 1.5)


def simulate_triode_amplifier():
    """Models a Class-A vacuum triode voltage amplifier (e.g. 6N8S / 6SN7) with pi-phase inversion."""
    e_anode = 250.0        # Anode supply voltage (V)
    r_load = 22_000.0      # Anode load resistor (Ohm)
    mu = 20.0              # Amplification factor
    u_bias = -4.0          # Grid quiescent bias (V)
    u_in_amp = 0.5         # Small grid input signal amplitude (V)

    # Solve operating point (quiescent current I_a0 and U_a0) via bisection
    lo, hi = 0.0, e_anode / r_load
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        u_a_try = e_anode - mid * r_load
        i_calc = triode_anode_current(u_bias, u_a_try, mu=mu)
        if i_calc > mid:
            lo = mid
        else:
            hi = mid
    i_a0 = 0.5 * (lo + hi)
    u_a0 = e_anode - i_a0 * r_load

    # Measure dynamic voltage gain over one input cycle
    u_a_max, u_a_min = -1e9, 1e9
    steps = 1000
    for s in range(steps):
        theta = (2.0 * math.pi * s) / steps
        u_g = u_bias + u_in_amp * math.sin(theta)
        # Solve instantaneous load line intersection
        lo, hi = 0.0, e_anode / r_load
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if triode_anode_current(u_g, e_anode - mid * r_load, mu=mu) > mid:
                lo = mid
            else:
                hi = mid
        u_a_inst = e_anode - 0.5 * (lo + hi) * r_load
        if u_a_inst > u_a_max:
            u_a_max = u_a_inst
        if u_a_inst < u_a_min:
            u_a_min = u_a_inst

    u_out_amp = 0.5 * (u_a_max - u_a_min)
    voltage_gain = u_out_amp / u_in_amp

    # Represent pi-phase inversion on Fano plane via e1 * e1 = -1
    psi_in = array("f", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    psi_inv = mul_octonion(psi_in, psi_in)

    print("=== 1. Vacuum Triode Class-A Amplifier (Child-Langmuir 3/2 Law) ===")
    print(f"Supply & Load (E_a / R_a) : {e_anode:.1f} V / {r_load/1e3:.1f} kOhm | Tube mu = {mu:.1f}")
    print(f"Quiescent Point (Q-point) : U_g0 = {u_bias:.1f} V -> I_a0 = {i_a0*1e3:.2f} mA, U_a0 = {u_a0:.1f} V")
    print(f"Signal Amplification      : u_in = {u_in_amp:.2f} V -> u_out = {u_out_amp:.2f} V (Gain K_u = -{voltage_gain:.2f}x)")
    print(f"Fano Phase Inversion      : e1 * e1 = {psi_inv[0]:.1f} (exact 180-deg anode phase reversal)\n")


def simulate_van_der_pol_oscillator(eps: float = 0.35, dt: float = 0.01, total_steps: int = 12_000):
    """Simulates a vacuum-tube Meissner / Van der Pol self-oscillator mapped onto S^7 Fano octonions."""
    # Start from microscopic cathode thermal noise u(0) = 1e-4
    u = 1.0e-4
    du = 0.0

    # RK4 integration of d^2u/dt^2 - eps*(1 - u^2)*du/dt + u = 0
    def deriv(x: float, v: float):
        return v, eps * (1.0 - x * x) * v - x

    # Map instantaneous oscillator phase (u, du) onto Fano octonion S^7 rotor
    psi = array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    u_axis = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    norm_u = math.sqrt(sum(x * x for x in u_axis))
    u_axis = [x / norm_u for x in u_axis]

    tail_peaks = []
    prev_du = 0.0

    t0 = time.perf_counter()
    for step in range(total_steps):
        k1_x, k1_v = deriv(u, du)
        k2_x, k2_v = deriv(u + 0.5 * dt * k1_x, du + 0.5 * dt * k1_v)
        k3_x, k3_v = deriv(u + 0.5 * dt * k2_x, du + 0.5 * dt * k2_v)
        k4_x, k4_v = deriv(u + dt * k3_x, du + dt * k3_v)

        u += (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
        du += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        # Record steady-state peaks in the last 30% of simulation
        if step > int(total_steps * 0.7) and prev_du > 0.0 and du <= 0.0:
            tail_peaks.append(abs(u))
        prev_du = du

        # Drive AVX2 Fano octonion state with instantaneous limit-cycle frequency
        inst_omega = 1.0 / (1.0 + 0.0625 * (eps ** 2))
        dtheta = inst_omega * dt
        step_op = array("f", [math.cos(dtheta)] + [math.sin(dtheta) * u_axis[i] for i in range(1, 8)])
        psi = mul_octonion(psi, step_op)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    steady_amp = sum(tail_peaks) / len(tail_peaks) if tail_peaks else abs(u)
    s7_norm = math.sqrt(sum(x * x for x in psi))

    print("=== 2. Vacuum-Tube Van der Pol Self-Oscillator (Limit Cycle on S^7) ===")
    print(f"Nonlinearity Parameter    : eps = {eps:.2f} | Initial Cathode Noise: u(0) = 1.00e-04 V")
    print(f"Limit-Cycle Stabilization : Steady Amplitude = {steady_amp:.5f} V (theoretical Van der Pol limit = 2.00000)")
    print(f"Amplification Growth Ratio: {steady_amp / 1.0e-4:,.0f}x self-excitation from thermal noise")
    print(f"AVX2 Fano S^7 Evolution   : {total_steps:,} steps in {elapsed_ms:.2f} ms | ||psi|| = {s7_norm:.7f}")


if __name__ == "__main__":
    simulate_triode_amplifier()
    simulate_van_der_pol_oscillator()
