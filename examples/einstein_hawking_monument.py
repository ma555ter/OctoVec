from array import array
import math
import time
from octovec import mul_octonion

# CODATA Fundamental Constants (The Triad: Planck, Boltzmann, Einstein)
C = 299_792_458.0                  # Einstein: Speed of light (m/s)
G = 6.67430e-11                    # Einstein: Gravitational constant (m^3 kg^-1 s^-2)
H = 6.62607015e-34                 # Planck: Quantum of action (J*s)
HBAR = H / (2.0 * math.pi)
K_B = 1.380649e-23                 # Boltzmann: Entropy constant (J/K)

# Astronomical Constants
M_SUN = 1.98847e30                 # Solar mass (kg)
R_SUN = 6.9634e8                   # Solar radius (m)
RAD_TO_ARCSEC = (180.0 / math.pi) * 3600.0


def simulate_einstein_geodesics():
    """Macro-scale Einstein GR: Gravitational light deflection & Mercury perihelion precession on S^7."""
    # 1. Gravitational lensing deflection angle near Solar limb: delta_theta = 4*G*M / (c^2 * R)
    r_schwarzschild_sun = (2.0 * G * M_SUN) / (C ** 2)
    deflection_rad = (2.0 * r_schwarzschild_sun) / R_SUN
    deflection_arcsec = deflection_rad * RAD_TO_ARCSEC

    # 2. Anomalous perihelion precession of Mercury per orbit & per century
    a_mercury = 5.790905e10        # Semi-major axis (m)
    e_mercury = 0.205630           # Orbital eccentricity
    period_mercury_days = 87.9691
    orbits_per_century = (365.25 * 100.0) / period_mercury_days

    precession_per_orbit = (3.0 * math.pi * r_schwarzschild_sun) / (a_mercury * (1.0 - e_mercury ** 2))
    precession_century_arcsec = precession_per_orbit * orbits_per_century * RAD_TO_ARCSEC

    # Map geodesic curvature rotation onto AVX2 Fano octonion sphere S^7
    psi = array("f", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Geodesic tangent along e3 (Einstein curvature axis)
    step_angle = deflection_rad
    rot_gr = array("f", [math.cos(step_angle), 0.0, 0.0, math.sin(step_angle), 0.0, 0.0, 0.0, 0.0])
    psi_bent = mul_octonion(psi, rot_gr)
    s7_norm = math.sqrt(sum(x * x for x in psi_bent))

    print("=== 1. Einstein Macro-Scale: Spacetime Geodesics on S^7 ===")
    print(f"Solar Schwarzschild Radius : R_S = {r_schwarzschild_sun:.2f} m")
    print(f"Gravitational Light Bending: {deflection_arcsec:.4f} arcsec (Eddington 1919 GR value: 1.7505\")")
    print(f"Mercury Perihelion Shift   : {precession_century_arcsec:.2f} arcsec/century (GR benchmark: 42.98\")")
    print(f"AVX2 Fano Geodesic Rotor   : ||psi_bent|| = {s7_norm:.7f} (metric curvature preserved)\n")


def simulate_hawking_synthesis(mass_solar: float = 10.0):
    """Unifies Planck (hbar), Boltzmann (k_B), and Einstein (G, c) at the Event Horizon."""
    mass_kg = mass_solar * M_SUN
    r_s = (2.0 * G * mass_kg) / (C ** 2)
    area_horizon = 4.0 * math.pi * (r_s ** 2)
    l_planck = math.sqrt((HBAR * G) / (C ** 3))

    # 1. Hawking Temperature: T_H = hbar * c^3 / (8 * pi * G * M * k_B)
    t_hawking = (HBAR * (C ** 3)) / (8.0 * math.pi * G * mass_kg * K_B)

    # 2. Bekenstein-Hawking Horizon Entropy: S_BH = k_B * A / (4 * L_P^2)
    horizon_bits = area_horizon / (4.0 * (l_planck ** 2))
    entropy_bh = K_B * horizon_bits

    # Map Horizon Area bits onto 125^N Fractal Klein Bottle depth
    fractal_depth = math.log(horizon_bits) / math.log(125.0)

    # 3. Fano Triad Closure: e1 (Planck) * e2 (Boltzmann) = +e3 (Einstein)
    e1_planck = array("f", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    e2_boltzmann = array("f", [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    e3_einstein = mul_octonion(e1_planck, e2_boltzmann)

    print(f"=== 2. Hawking Horizon Synthesis (M = {mass_solar:.1f} M_sun Black Hole) ===")
    print(f"Event Horizon Radius (R_S) : {r_s / 1e3:.3f} km | Area = {area_horizon:.4e} m^2")
    print(f"Hawking Temperature (T_H)  : {t_hawking:.4e} K (bridges hbar, k_B, G, c)")
    print(f"Bekenstein-Hawking Entropy : S_BH = {entropy_bh:.4e} J/K ({horizon_bits:.4e} Planck horizon bits)")
    print(f"125^N Fractal Horizon Depth: N = log_125(A / 4*L_P^2) = {fractal_depth:.2f} levels")
    print(f"Fano Triad Closure         : e1(Planck) * e2(Boltzmann) = +e3(Einstein) [e3 = {e3_einstein[3]:.1f}]")


if __name__ == "__main__":
    simulate_einstein_geodesics()
    simulate_hawking_synthesis(mass_solar=10.0)
