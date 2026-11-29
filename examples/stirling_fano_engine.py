from array import array
import math
import time
from octovec import mul_octonion

R_GAS = 8.314462618  # Universal gas constant (J / mol*K)


def simulate_stirling_fano(
    t_hot: float = 900.0,
    t_cold: float = 300.0,
    n_moles: float = 1.0,
    v_min: float = 1.0e-3,
    v_max: float = 2.0e-3,
    regen_efficiency: float = 1.0,
    steps: int = 10_000,
):
    """Simulates a closed-cycle Stirling engine driven by orthogonal Fano octonion rotors (e1, e2 -> e3)."""
    carnot_limit = 1.0 - (t_cold / t_hot)
    gamma_gas = 1.4  # Diatomic working gas (e.g., H2 / N2)
    c_v = R_GAS / (gamma_gas - 1.0)

    v_mean = 0.5 * (v_max + v_min)
    v_amp = 0.5 * (v_max - v_min)

    # Incremental AVX2 Fano rotors for power piston (e1) and displacer (e2, +pi/2 phase lead)
    dtheta = (2.0 * math.pi) / steps
    cos_dt = math.cos(dtheta)
    sin_dt = math.sin(dtheta)

    rot_e1 = array("f", [cos_dt, sin_dt, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rot_e2 = array("f", [cos_dt, 0.0, sin_dt, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Initial states: power piston at theta=0, displacer leading by +pi/2 on orthogonal Fano axis e2
    psi_power = array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    psi_disp = array("f", [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    total_work_j = 0.0
    q_in_j = 0.0
    fano_e3_integral = 0.0

    # Previous volume at theta=0: V(0) = v_mean - v_amp * cos(0) = v_min
    prev_v = v_min

    t0 = time.perf_counter()
    for _ in range(steps):
        psi_power = mul_octonion(psi_power, rot_e1)
        psi_disp = mul_octonion(psi_disp, rot_e2)

        # Non-commutative Fano coupling: e1 * e2 = +e3 (extracts net cycle torque along e3)
        coupled = mul_octonion(psi_disp, psi_power)
        fano_e3_integral += coupled[3] * dtheta

        # Extract harmonic phases from S^7 octonion components
        cos_theta = psi_power[0]      # cos(theta)
        sin_theta = psi_power[1]      # sin(theta)
        sin_disp = psi_disp[2]        # cos(theta) -> hot-space fraction modulation

        # Instantaneous volume & effective temperature in Schmidt closed-cycle approximation
        vol = v_mean - v_amp * cos_theta
        dv = vol - prev_v
        prev_v = vol

        # Hot vs cold volume weighting driven by 90-degree phase-shifted displacer
        hot_frac = 0.5 * (1.0 + sin_disp)
        t_eff = t_cold + (t_hot - t_cold) * hot_frac

        # Instantaneous pressure P = n * R * T_eff / V and differential work dW = P * dV
        pressure = (n_moles * R_GAS * t_eff) / vol
        dw = pressure * dv
        total_work_j += dw

        # Heat absorbed during expansion half-cycle (sin_theta > 0)
        if sin_theta > 0.0:
            q_in_j += dw

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Regenerator loss penalty when regen_efficiency < 1.0
    q_regen_ideal = n_moles * c_v * (t_hot - t_cold)
    q_regen_loss = (1.0 - regen_efficiency) * q_regen_ideal
    q_total_supplied = q_in_j + q_regen_loss

    thermal_eff = total_work_j / q_total_supplied
    norm_p = math.sqrt(sum(x * x for x in psi_power))
    norm_d = math.sqrt(sum(x * x for x in psi_disp))

    print(f"=== Octonion Stirling Engine (Regen Efficiency = {regen_efficiency*100:.0f}%) ===")
    print(f"Reservoirs (T_hot / T_cold): {t_hot:.1f} K / {t_cold:.1f} K | Carnot Limit: {carnot_limit*100:.2f}%")
    print(f"AVX2 Fano Cycle Evolution  : {steps:,} steps in {elapsed_ms:.2f} ms (||psi_p||={norm_p:.6f}, ||psi_d||={norm_d:.6f})")
    print(f"Fano Torque Integral (e3)  : int(Im_e3(psi_d * psi_p) dtheta) = {fano_e3_integral:.6f} (pi = {math.pi:.6f})")
    print(f"Net Cycle Work (W = oint PdV): {total_work_j:.2f} J | Regenerator Heat: {q_regen_ideal:.2f} J (loss: {q_regen_loss:.2f} J)")
    print(f"Achieved Thermal Efficiency: {thermal_eff*100:.2f}% (Carnot ratio: {(thermal_eff/carnot_limit)*100:.2f}%)\n")


if __name__ == "__main__":
    simulate_stirling_fano(t_hot=900.0, t_cold=300.0, regen_efficiency=1.0)
    simulate_stirling_fano(t_hot=900.0, t_cold=300.0, regen_efficiency=0.85)
