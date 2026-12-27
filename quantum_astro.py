#!/usr/bin/env python3
"""Quantum basics, relativity, and astronomy. Stdlib only, deterministic.

Constants: CODATA 2022 / IAU nominal values, labelled in output via
`constants` where used. SI units in/out unless the field name says
otherwise (eV, pc, AU, magnitudes). Fail loud on unphysical input.
"""
import math

from core import StatsError, _out, fmt, num

# CODATA 2022 (exact SI where defined) + IAU nominal solar/planetary.
C = 299_792_458.0            # m/s, exact
H = 6.62607015e-34           # J s, exact
HBAR = H / (2 * math.pi)
E_CHARGE = 1.602176634e-19   # C, exact; 1 eV in J
M_E = 9.109383713e-31        # kg
K_B = 1.380649e-23           # J/K, exact
G = 6.67430e-11              # m^3 kg^-1 s^-2
SIGMA = 5.670374419e-8       # W m^-2 K^-4
WIEN_B = 2.897771955e-3      # m K
AU = 1.495978707e11          # m, exact definition
PC = 3.0856775814913673e16   # m
LY = C * 365.25 * 86400
M_SUN = 1.98847e30           # kg
L_SUN = 3.828e26             # W, IAU nominal
R_SUN = 6.957e8              # m, IAU nominal
M_EARTH = 5.9722e24          # kg
R_EARTH = 6.371e6            # m
RYDBERG_EV = 13.605693122994  # eV, CODATA


def _pos(x, name):
    v = num(x, name)
    if v <= 0:
        raise StatsError(f"{name} must be > 0")
    return v


def _nonneg(x, name):
    v = num(x, name)
    if v < 0:
        raise StatsError(f"{name} must be >= 0")
    return v


def _int(x, name, lo=1):
    v = num(x, name)
    if v != int(v) or v < lo:
        raise StatsError(f"{name} must be an integer >= {lo}")
    return int(v)


def quantum_astro(op, digits=None, rounding="half_even", **kw):
    """Quantum/relativity/astronomy equations. op selects the formula;
    see README/SPEC for the op list. SI in/out, constants CODATA-labelled."""
    if not isinstance(op, str):
        raise StatsError("op must be a string")
    f = lambda v: fmt(v, digits, rounding)  # noqa: E731

    def out(d, formatted):
        return _out(d, formatted, digits, rounding)

    # ------------------------------------------------------------- quantum
    if op == "photon":
        given = [k for k in ("wavelength_m", "frequency_hz", "energy_ev") if k in kw]
        if len(given) != 1:
            raise StatsError("photon needs exactly one of wavelength_m, frequency_hz, energy_ev")
        if "wavelength_m" in kw:
            lam = _pos(kw["wavelength_m"], "wavelength_m"); nu = C / lam
        elif "frequency_hz" in kw:
            nu = _pos(kw["frequency_hz"], "frequency_hz"); lam = C / nu
        else:
            ev = _pos(kw["energy_ev"], "energy_ev"); nu = ev * E_CHARGE / H; lam = C / nu
        e_j = H * nu
        return out({"wavelength_m": lam, "frequency_hz": nu, "energy_j": e_j,
                    "energy_ev": e_j / E_CHARGE, "momentum_kg_m_s": e_j / C,
                    "constants": "h, c exact SI; e exact SI"},
                   f"E = {f(e_j / E_CHARGE)} eV ({f(e_j)} J), lambda = {f(lam)} m, f = {f(nu)} Hz")
    if op == "de_broglie":
        m = _pos(kw.get("mass_kg"), "mass_kg"); v = _pos(kw.get("velocity_m_s"), "velocity_m_s")
        if v >= C:
            raise StatsError("velocity_m_s must be < c; use relativistic momentum separately")
        lam = H / (m * v)
        return out({"wavelength_m": lam, "momentum_kg_m_s": m * v},
                   f"lambda = {f(lam)} m")
    if op == "uncertainty":
        if "delta_x_m" in kw:
            dx = _pos(kw["delta_x_m"], "delta_x_m"); dp = HBAR / (2 * dx)
            d = {"delta_p_min_kg_m_s": dp}
            if "mass_kg" in kw:
                d["delta_v_min_m_s"] = dp / _pos(kw["mass_kg"], "mass_kg")
            return out(d, f"delta_p >= {f(dp)} kg m/s")
        if "delta_t_s" in kw:
            dt = _pos(kw["delta_t_s"], "delta_t_s"); de = HBAR / (2 * dt)
            return out({"delta_e_min_j": de, "delta_e_min_ev": de / E_CHARGE},
                       f"delta_E >= {f(de / E_CHARGE)} eV")
        raise StatsError("uncertainty needs delta_x_m or delta_t_s")
    if op == "bohr":
        n = _int(kw.get("n"), "n"); z = _int(kw.get("z", 1), "z")
        e_ev = -RYDBERG_EV * z * z / (n * n)
        r = 5.29177210544e-11 * n * n / z  # Bohr radius CODATA
        d = {"energy_ev": e_ev, "radius_m": r, "constants": "Rydberg energy, Bohr radius CODATA"}
        if "n_final" in kw:
            nf = _int(kw["n_final"], "n_final")
            if nf == n:
                raise StatsError("n_final must differ from n")
            de = abs(RYDBERG_EV * z * z * (1 / nf**2 - 1 / n**2))
            d.update({"photon_energy_ev": de,
                      "photon_wavelength_m": H * C / (de * E_CHARGE)})
        return out(d, f"E_{n} = {f(e_ev)} eV, r = {f(r)} m")
    if op == "blackbody":
        t = _pos(kw.get("temperature_k"), "temperature_k")
        lam_max = WIEN_B / t
        flux = SIGMA * t**4
        d = {"peak_wavelength_m": lam_max, "surface_flux_w_m2": flux,
             "constants": "Wien b, Stefan-Boltzmann sigma CODATA"}
        if "radius_m" in kw:
            r = _pos(kw["radius_m"], "radius_m")
            d["luminosity_w"] = 4 * math.pi * r * r * flux
        return out(d, f"lambda_max = {f(lam_max)} m, flux = {f(flux)} W/m^2")
    if op == "photoelectric":
        lam = _pos(kw.get("wavelength_m"), "wavelength_m")
        phi = _nonneg(kw.get("work_function_ev"), "work_function_ev")
        e_ev = H * C / lam / E_CHARGE
        ke = e_ev - phi
        d = {"photon_energy_ev": e_ev, "max_kinetic_energy_ev": max(ke, 0.0),
             "emits": ke > 0, "stopping_potential_v": max(ke, 0.0),
             "threshold_wavelength_m": H * C / (phi * E_CHARGE) if phi > 0 else None}
        return out(d, f"photon {f(e_ev)} eV, KE_max = {f(max(ke, 0.0))} eV"
                   + ("" if ke > 0 else " (no emission)"))
    if op == "compton":
        theta = num(kw.get("angle_deg"), "angle_deg")
        if not 0 <= theta <= 180:
            raise StatsError("angle_deg must be 0..180")
        shift = H / (M_E * C) * (1 - math.cos(math.radians(theta)))
        d = {"wavelength_shift_m": shift, "compton_wavelength_m": H / (M_E * C)}
        if "wavelength_m" in kw:
            d["scattered_wavelength_m"] = _pos(kw["wavelength_m"], "wavelength_m") + shift
        return out(d, f"delta_lambda = {f(shift)} m")
    # ---------------------------------------------------------- relativity
    if op in ("relativity", "gamma"):
        beta = num(kw.get("beta", kw.get("velocity_m_s", 0) / C if "velocity_m_s" in kw else None), "beta") \
            if ("beta" in kw or "velocity_m_s" in kw) else None
        if beta is None:
            raise StatsError("relativity needs beta or velocity_m_s")
        if not 0 <= beta < 1:
            raise StatsError("beta must be 0 <= beta < 1")
        gamma = 1 / math.sqrt(1 - beta * beta)
        d = {"beta": beta, "gamma": gamma, "velocity_m_s": beta * C}
        if "proper_time_s" in kw:
            d["dilated_time_s"] = gamma * _nonneg(kw["proper_time_s"], "proper_time_s")
        if "proper_length_m" in kw:
            d["contracted_length_m"] = _pos(kw["proper_length_m"], "proper_length_m") / gamma
        if "mass_kg" in kw:
            m = _pos(kw["mass_kg"], "mass_kg")
            d.update({"rest_energy_j": m * C * C, "total_energy_j": gamma * m * C * C,
                      "kinetic_energy_j": (gamma - 1) * m * C * C,
                      "momentum_kg_m_s": gamma * m * beta * C})
        return out(d, f"gamma = {f(gamma)} at beta = {f(beta)}")
    if op == "velocity_addition":
        u = num(kw.get("u_m_s"), "u_m_s"); v = num(kw.get("v_m_s"), "v_m_s")
        if abs(u) >= C or abs(v) >= C:
            raise StatsError("velocities must be < c in magnitude")
        w = (u + v) / (1 + u * v / C**2)
        return out({"result_m_s": w, "beta": w / C}, f"u' = {f(w)} m/s")
    if op == "relativistic_doppler":
        beta = num(kw.get("beta"), "beta")
        if not -1 < beta < 1:
            raise StatsError("beta must be -1 < beta < 1 (positive = receding)")
        ratio = math.sqrt((1 + beta) / (1 - beta))
        d = {"wavelength_ratio": ratio, "redshift_z": ratio - 1}
        if "wavelength_m" in kw:
            d["observed_wavelength_m"] = _pos(kw["wavelength_m"], "wavelength_m") * ratio
        return out(d, f"lambda_obs/lambda_emit = {f(ratio)}, z = {f(ratio - 1)}")
    # ----------------------------------------------------------- astronomy
    if op == "kepler":
        m = _pos(kw.get("central_mass_kg", M_SUN), "central_mass_kg")
        if "semi_major_axis_m" in kw:
            a = _pos(kw["semi_major_axis_m"], "semi_major_axis_m")
            period = 2 * math.pi * math.sqrt(a**3 / (G * m))
        elif "period_s" in kw:
            period = _pos(kw["period_s"], "period_s")
            a = (G * m * period**2 / (4 * math.pi**2)) ** (1 / 3)
        else:
            raise StatsError("kepler needs semi_major_axis_m or period_s")
        return out({"semi_major_axis_m": a, "semi_major_axis_au": a / AU,
                    "period_s": period, "period_years": period / (365.25 * 86400),
                    "constants": "G CODATA"},
                   f"a = {f(a / AU)} AU, period = {f(period / (365.25 * 86400))} yr")
    if op == "orbit":
        m = _pos(kw.get("central_mass_kg", M_EARTH), "central_mass_kg")
        r = _pos(kw.get("radius_m"), "radius_m")
        v = math.sqrt(G * m / r)
        return out({"circular_velocity_m_s": v, "period_s": 2 * math.pi * r / v,
                    "escape_velocity_m_s": math.sqrt(2) * v,
                    "surface_gravity_m_s2": G * m / r**2},
                   f"v_orbit = {f(v)} m/s, v_escape = {f(math.sqrt(2) * v)} m/s")
    if op == "vis_viva":
        m = _pos(kw.get("central_mass_kg", M_SUN), "central_mass_kg")
        r = _pos(kw.get("radius_m"), "radius_m")
        a = _pos(kw.get("semi_major_axis_m"), "semi_major_axis_m")
        val = G * m * (2 / r - 1 / a)
        if val < 0:
            raise StatsError("unbound/impossible orbit for given r and a")
        return out({"velocity_m_s": math.sqrt(val)}, f"v = {f(math.sqrt(val))} m/s")
    if op == "magnitude":
        if "absolute_magnitude" in kw and "distance_pc" in kw:
            big_m = num(kw["absolute_magnitude"], "absolute_magnitude")
            d_pc = _pos(kw["distance_pc"], "distance_pc")
            m_app = big_m + 5 * math.log10(d_pc / 10)
            return out({"apparent_magnitude": m_app, "distance_modulus": m_app - big_m},
                       f"m = {f(m_app)} (distance modulus {f(m_app - big_m)})")
        if "apparent_magnitude" in kw and "absolute_magnitude" in kw:
            dm = num(kw["apparent_magnitude"], "apparent_magnitude") - \
                num(kw["absolute_magnitude"], "absolute_magnitude")
            d_pc = 10 ** (dm / 5 + 1)
            return out({"distance_pc": d_pc, "distance_ly": d_pc * PC / LY,
                        "distance_modulus": dm}, f"distance = {f(d_pc)} pc")
        if "luminosity_w" in kw:
            lum = _pos(kw["luminosity_w"], "luminosity_w")
            big_m = 4.74 - 2.5 * math.log10(lum / L_SUN)  # Sun M_bol IAU nominal
            d = {"absolute_bolometric_magnitude": big_m, "luminosity_solar": lum / L_SUN}
            if "distance_m" in kw:
                dist = _pos(kw["distance_m"], "distance_m")
                d["flux_w_m2"] = lum / (4 * math.pi * dist**2)
            return out(d, f"M_bol = {f(big_m)}")
        raise StatsError("magnitude needs (absolute_magnitude+distance_pc), "
                         "(apparent+absolute), or luminosity_w")
    if op == "parallax":
        p = _pos(kw.get("parallax_arcsec"), "parallax_arcsec")
        d_pc = 1 / p
        return out({"distance_pc": d_pc, "distance_ly": d_pc * PC / LY,
                    "distance_m": d_pc * PC}, f"distance = {f(d_pc)} pc")
    if op == "hubble":
        h0 = _pos(kw.get("h0_km_s_mpc", 70.0), "h0_km_s_mpc")
        if "distance_mpc" in kw:
            dist = _nonneg(kw["distance_mpc"], "distance_mpc")
            v = h0 * dist
            return out({"recession_velocity_km_s": v, "redshift_z_approx": v * 1000 / C,
                        "note": "linear Hubble law; z approx v/c, low-z only"},
                       f"v = {f(v)} km/s")
        if "velocity_km_s" in kw:
            v = _nonneg(kw["velocity_km_s"], "velocity_km_s")
            return out({"distance_mpc": v / h0, "note": "linear Hubble law, low-z only"},
                       f"distance = {f(v / h0)} Mpc")
        raise StatsError("hubble needs distance_mpc or velocity_km_s")
    if op == "schwarzschild":
        m = _pos(kw.get("mass_kg", M_SUN), "mass_kg")
        rs = 2 * G * m / C**2
        return out({"schwarzschild_radius_m": rs, "mass_solar": m / M_SUN},
                   f"r_s = {f(rs)} m")
    if op == "roche":
        rho_p = _pos(kw.get("primary_density_kg_m3"), "primary_density_kg_m3")
        rho_s = _pos(kw.get("satellite_density_kg_m3"), "satellite_density_kg_m3")
        r_p = _pos(kw.get("primary_radius_m"), "primary_radius_m")
        rigid = 1.26 * r_p * (rho_p / rho_s) ** (1 / 3)
        fluid = 2.44 * r_p * (rho_p / rho_s) ** (1 / 3)
        return out({"roche_limit_rigid_m": rigid, "roche_limit_fluid_m": fluid},
                   f"Roche fluid = {f(fluid)} m, rigid = {f(rigid)} m")
    if op == "hill_sphere":
        a = _pos(kw.get("semi_major_axis_m"), "semi_major_axis_m")
        m = _pos(kw.get("mass_kg"), "mass_kg")
        big_m = _pos(kw.get("central_mass_kg", M_SUN), "central_mass_kg")
        r_h = a * (m / (3 * big_m)) ** (1 / 3)
        return out({"hill_radius_m": r_h, "hill_radius_au": r_h / AU},
                   f"Hill radius = {f(r_h)} m ({f(r_h / AU)} AU)")
    if op == "synodic":
        p1 = _pos(kw.get("period1_s"), "period1_s")
        p2 = _pos(kw.get("period2_s"), "period2_s")
        if p1 == p2:
            raise StatsError("equal periods never repeat relative geometry")
        s = 1 / abs(1 / p1 - 1 / p2)
        return out({"synodic_period_s": s, "synodic_period_days": s / 86400},
                   f"synodic period = {f(s / 86400)} days")
    if op == "angular_size":
        size = _pos(kw.get("size_m"), "size_m")
        dist = _pos(kw.get("distance_m"), "distance_m")
        theta = 2 * math.atan(size / (2 * dist))
        return out({"angular_size_rad": theta, "angular_size_deg": math.degrees(theta),
                    "angular_size_arcsec": math.degrees(theta) * 3600},
                   f"angular size = {f(math.degrees(theta))} deg")
    if op == "stellar":
        # Stefan-Boltzmann: given any two of L, R, T solve third.
        given = [k for k in ("luminosity_w", "radius_m", "temperature_k") if k in kw]
        if len(given) != 2:
            raise StatsError("stellar needs exactly two of luminosity_w, radius_m, temperature_k")
        if "temperature_k" not in kw:
            lum = _pos(kw["luminosity_w"], "luminosity_w"); r = _pos(kw["radius_m"], "radius_m")
            t = (lum / (4 * math.pi * r**2 * SIGMA)) ** 0.25
        elif "radius_m" not in kw:
            lum = _pos(kw["luminosity_w"], "luminosity_w")
            t = _pos(kw["temperature_k"], "temperature_k")
            r = math.sqrt(lum / (4 * math.pi * SIGMA * t**4))
        else:
            r = _pos(kw["radius_m"], "radius_m"); t = _pos(kw["temperature_k"], "temperature_k")
            lum = 4 * math.pi * r**2 * SIGMA * t**4
        return out({"luminosity_w": lum, "luminosity_solar": lum / L_SUN,
                    "radius_m": r, "radius_solar": r / R_SUN, "temperature_k": t},
                   f"L = {f(lum / L_SUN)} L_sun, R = {f(r / R_SUN)} R_sun, T = {f(t)} K")
    if op == "constants":
        return out({"c_m_s": C, "h_j_s": H, "hbar_j_s": HBAR, "e_c": E_CHARGE,
                    "m_e_kg": M_E, "k_b_j_k": K_B, "g_si": G, "sigma": SIGMA,
                    "au_m": AU, "pc_m": PC, "ly_m": LY, "m_sun_kg": M_SUN,
                    "l_sun_w": L_SUN, "source": "CODATA 2022 / IAU nominal"},
                   "CODATA 2022 / IAU nominal constants")
    raise StatsError(f"unknown op {op!r}")
