#!/usr/bin/env python3
"""Thermodynamics, waves, optics, electricity, magnetism, AC circuits.

Stdlib only, deterministic. One entry point, following core.py/units.py
conventions: bad input raises StatsError (fail loud, never guess a missing
quantity), results are JSON-serialisable dicts with ``result``, ``unit``
and a ``formatted`` string naming the SI unit, and ``digits``/``rounding``
apply once, at formatting. All inputs are SI (metres, seconds, kelvin,
pascals, joules, coulombs, tesla, ...); angles are degrees where the
parameter name says ``_deg``. Unknown parameters are rejected.

Ops and their parameters (``*`` = optional):

Thermo:
  ideal_gas            exactly 3 of pressure_pa, volume_m3, moles,
                       temperature_k -> solves the fourth (PV = nRT)
  heat                 mass_kg, specific_heat_j_per_kg_k, and delta_t_k
                       or t_initial_k+t_final_k -> Q = mc dT (joules)
  latent_heat          mass_kg, latent_heat_j_per_kg -> Q = mL
  thermal_expansion    initial_value, coefficient_per_k (linear alpha),
                       delta_t_k, mode*=linear|area|volume (factors
                       1/2/3, first-order) -> result=change, final_value
  carnot_efficiency    t_hot_k, t_cold_k -> 1 - Tc/Th (fraction+percent)
  rms_speed            temperature_k and molar_mass_kg_per_mol or
                       molecular_mass_kg -> sqrt(3RT/M)
  isobaric_work        pressure_pa, volume_initial_m3, volume_final_m3
                       -> W = P dV, work done BY the gas
  isothermal_work      moles, temperature_k, volume_initial_m3,
                       volume_final_m3 -> W = nRT ln(Vf/Vi), by the gas
  adiabatic_temperature gamma, t_initial_k, volume_initial_m3,
                       volume_final_m3 -> T2 = T1 (V1/V2)^(gamma-1)
  adiabatic_pressure   gamma, pressure_initial_pa, volume_initial_m3,
                       volume_final_m3 -> P2 = P1 (V1/V2)^gamma
  adiabatic_work       gamma, pressure_initial_pa, volume_initial_m3,
                       pressure_final_pa, volume_final_m3
                       -> W = (P1V1 - P2V2)/(gamma-1), by the gas
  stefan_boltzmann     temperature_k, area_m2*=1, emissivity*=1
                       -> radiated power (W); flux_w_per_m2 also given
  wien_peak            temperature_k -> peak wavelength (m, nm also)

Waves:
  wave_speed           exactly 2 of speed_m_per_s, frequency_hz,
                       wavelength_m -> solves the third (v = f lambda)
  period_frequency     exactly 1 of period_s, frequency_hz -> the other,
                       plus angular_frequency_rad_per_s
  doppler              frequency_hz, wave_speed_m_per_s,
                       source_speed_toward_observer_m_per_s*=0,
                       observer_speed_toward_source_m_per_s*=0
                       -> f' = f (v+vo)/(v-vs); speeds toward each other
                       are positive, away negative
  beat_frequency       frequency1_hz, frequency2_hz -> |f1-f2|
  standing_wave        kind=string|pipe_open|pipe_closed, length_m,
                       harmonic*=1, and wave_speed_m_per_s or (string
                       only) tension_n+linear_density_kg_per_m.
                       Closed pipe: odd harmonics only.
  sound_intensity      power_w and distance_m (isotropic, P/4 pi r^2)
                       or area_m2 (P/A) -> W/m^2
  decibel_level        intensity_w_per_m2,
                       reference_intensity_w_per_m2*=1e-12 -> dB
  intensity_from_decibel level_db, reference_intensity_w_per_m2*=1e-12
  shm                  amplitude_m, exactly 1 of
                       angular_frequency_rad_per_s/frequency_hz/period_s,
                       time_s*=0, phase_rad*=0
                       -> x = A cos(wt+phi), velocity, acceleration
  wave_displacement    amplitude_m, wavelength_m, frequency_hz,
                       position_m*=0, time_s*=0, phase_rad*=0
                       -> y = A sin(kx - wt + phi)

Optics (real-is-positive sign convention):
  snell                n1, n2, exactly 1 of angle1_deg, angle2_deg
                       (from the normal); total internal reflection is
                       an error, not a guessed angle
  critical_angle       n1, n2 (n1 > n2) -> asin(n2/n1) in degrees
  thin_lens            exactly 2 of focal_length_m, object_distance_m,
                       image_distance_m -> the third + magnification
  mirror               as thin_lens, or radius_of_curvature_m for
                       focal_length_m (f = R/2, concave positive)
  lens_power           exactly 1 of focal_length_m, power_diopters
  diffraction_grating  wavelength_m, order*=1, and grating_spacing_m or
                       lines_per_meter -> angle_deg of the order
  single_slit          wavelength_m, slit_width_m, order*=1 (nonzero)
                       -> angle_deg of that diffraction minimum
  double_slit          wavelength_m, slit_separation_m, order*=1,
                       screen_distance_m* -> angle_deg, and with a
                       screen: fringe_spacing_m, position_m

Electricity:
  ohm                  exactly 2 of voltage_v, current_a, resistance_ohm
  electric_power       exactly 2 of voltage_v, current_a, resistance_ohm
                       -> P (W) plus the third quantity
  resistors_series     resistances_ohm (list)
  resistors_parallel   resistances_ohm (list; a 0 ohm branch shorts to 0)
  capacitors_series    capacitances_f (list)
  capacitors_parallel  capacitances_f (list)
  rc_time_constant     resistance_ohm, capacitance_f -> tau = RC
  rc_charge            capacitance_f, voltage_v (source voltage when
                       charging, initial capacitor voltage when
                       discharging), time_s, mode*=charging|discharging,
                       and resistance_ohm or time_constant_s
  coulomb_force        charge1_c, charge2_c, distance_m -> magnitude (N)
                       plus attractive/repulsive
  electric_field       charge_c, distance_m -> signed radial E (V/m),
                       outward positive
  electric_potential   charge_c, distance_m -> V = kq/r (zero at infinity)
  electric_potential_energy charge1_c, charge2_c, distance_m -> kq1q2/r
  capacitance_parallel_plate area_m2, separation_m,
                       dielectric_constant*=1 -> C = k eps0 A/d
  capacitor_charge     exactly 2 of charge_c, capacitance_f, voltage_v
  capacitor_energy     capacitance_f and voltage_v or charge_c -> U (J)

Magnetism:
  lorentz_force        charge_c, speed_m_per_s, magnetic_field_t,
                       angle_deg*=90 (between v and B) -> |q|vB sin
  magnetic_force_wire  current_a, length_m, magnetic_field_t, angle_deg*=90
  magnetic_field_wire  current_a, distance_m -> B = mu0 I/(2 pi r)
  solenoid_field       current_a and turns+length_m or turns_per_meter
                       -> B = mu0 n I (ideal long solenoid)
  magnetic_flux        magnetic_field_t, area_m2, angle_deg*=0
                       (between B and the surface normal) -> BA cos
  faraday_emf          delta_time_s, turns*=1, and delta_flux_wb or
                       flux_initial_wb+flux_final_wb
                       -> signed EMF = -N dPhi/dt, magnitude also given
  motional_emf         magnetic_field_t, length_m, speed_m_per_s,
                       angle_deg*=90 -> B L v sin
  cyclotron_radius     mass_kg, speed_m_per_s, charge_c,
                       magnetic_field_t -> r = mv/(|q|B), plus
                       cyclotron frequency/period

AC circuits (series RLC):
  reactance            frequency_hz and inductance_h and/or capacitance_f
                       -> XL, XC, net reactance XL-XC
  ac_impedance         resistance_ohm*=0, inductance_h*, capacitance_f*,
                       frequency_hz (required with L or C),
                       voltage_rms_v* -> |Z|, phase_deg, and with a
                       voltage: current_rms_a, average/apparent/reactive
                       power, power_factor
  resonance_frequency  inductance_h, capacitance_f, resistance_ohm*
                       -> f0 = 1/(2 pi sqrt(LC)); Q/bandwidth with R
  rms_value            exactly 1 of peak, rms, peak_to_peak (sinusoid)
  transformer          primary_voltage_v and turns_ratio (Ns/Np) or
                       turns_primary+turns_secondary,
                       primary_current_a* -> secondary voltage (ideal)
  ac_power             voltage_rms_v, current_rms_a, and phase_deg
                       (voltage minus current) or power_factor
"""
import math
from decimal import InvalidOperation

from core import ROUNDING, StatsError, _out, fmt, num, nums

# CODATA / exact-SI constants.
R_GAS = 8.31446261815324          # J/(mol K), exact via k_B * N_A
K_BOLTZMANN = 1.380649e-23        # J/K, exact
AVOGADRO = 6.02214076e23          # 1/mol, exact
STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2 K^4)
WIEN_B = 2.897771955e-3           # m K
SPEED_OF_LIGHT = 299792458.0      # m/s, exact
EPSILON_0 = 8.8541878128e-12      # F/m
MU_0 = 4 * math.pi * 1e-7         # H/m (approx; pre-2019 exact value)
COULOMB_K = 1 / (4 * math.pi * EPSILON_0)  # N m^2/C^2

_MISSING = object()


def _take(kw, name, default=_MISSING):
    if name in kw:
        return kw.pop(name)
    if default is _MISSING:
        raise StatsError(f"{name} is required")
    return default


def _num(kw, name, kind="any", default=_MISSING):
    raw = _take(kw, name, default)
    if raw is None and default is None:
        return None
    v = num(raw, name)
    if kind == "pos" and v <= 0:
        raise StatsError(f"{name} must be > 0")
    if kind == "nonneg" and v < 0:
        raise StatsError(f"{name} must be >= 0")
    if kind == "nonzero" and v == 0:
        raise StatsError(f"{name} must be != 0")
    return v


def _int(kw, name, default=_MISSING, minimum=None, nonzero=False):
    raw = _take(kw, name, default)
    v = num(raw, name)
    if v != int(v):
        raise StatsError(f"{name} must be an integer")
    v = int(v)
    if minimum is not None and v < minimum:
        raise StatsError(f"{name} must be >= {minimum}")
    if nonzero and v == 0:
        raise StatsError(f"{name} must be != 0")
    return v


def _choice(kw, name, options, default=_MISSING):
    v = _take(kw, name, default)
    if v not in options:
        raise StatsError(f"{name} must be one of {sorted(options)}")
    return v


def _list(kw, name, kind="pos"):
    vs = nums(_take(kw, name), name)
    for v in vs:
        if kind == "pos" and v <= 0:
            raise StatsError(f"{name} entries must be > 0")
        if kind == "nonneg" and v < 0:
            raise StatsError(f"{name} entries must be >= 0")
    return vs


def _angle(kw, name, default=_MISSING, hi=180.0):
    v = _num(kw, name, "nonneg", default)
    if v is not None and v > hi:
        raise StatsError(f"{name} must be 0..{hi:g} degrees")
    return v


def _f(x, digits, rounding):
    try:
        return fmt(x, digits, rounding)
    except InvalidOperation:
        raise StatsError("result too large to format with those digits")


def _result(value, unit, label, digits, rounding, **extra):
    if not math.isfinite(value):
        raise StatsError("result is not finite")
    out = {"result": value, "unit": unit, **extra}
    text = f"{label} = {_f(value, digits, rounding)}"
    if unit:
        text += f" {unit}"
    return _out(out, text)


def _exactly(kw, names, count, what):
    present = [n for n in names if n in kw]
    if len(present) != count:
        raise StatsError(
            f"{what}: provide exactly {count} of {', '.join(names)} "
            f"(got {', '.join(present) or 'none'})")
    return present


# ------------------------------------------------------------------- thermo
def _ideal_gas(kw, digits, rounding):
    names = ("pressure_pa", "volume_m3", "moles", "temperature_k")
    _exactly(kw, names, 3, "ideal_gas")
    vals = {n: _num(kw, n, "pos", None) for n in names}
    missing = next(n for n in names if vals[n] is None)
    p, v, n, t = (vals[x] for x in names)
    if missing == "pressure_pa":
        vals[missing] = n * R_GAS * t / v
        unit, label = "Pa", "pressure"
    elif missing == "volume_m3":
        vals[missing] = n * R_GAS * t / p
        unit, label = "m^3", "volume"
    elif missing == "moles":
        vals[missing] = p * v / (R_GAS * t)
        unit, label = "mol", "moles"
    else:
        vals[missing] = p * v / (n * R_GAS)
        unit, label = "K", "temperature"
    return _result(vals[missing], unit, label, digits, rounding,
                   solved_for=missing, **vals)


def _heat(kw, digits, rounding):
    mass = _num(kw, "mass_kg", "nonneg")
    c = _num(kw, "specific_heat_j_per_kg_k", "pos")
    if "delta_t_k" in kw:
        if "t_initial_k" in kw or "t_final_k" in kw:
            raise StatsError("give delta_t_k or t_initial_k+t_final_k, not both")
        dt = _num(kw, "delta_t_k")
    else:
        dt = _num(kw, "t_final_k", "nonneg") - _num(kw, "t_initial_k", "nonneg")
    return _result(mass * c * dt, "J", "heat Q", digits, rounding,
                   delta_t_k=dt)


def _latent_heat(kw, digits, rounding):
    mass = _num(kw, "mass_kg", "nonneg")
    latent = _num(kw, "latent_heat_j_per_kg", "pos")
    return _result(mass * latent, "J", "heat Q", digits, rounding)


def _thermal_expansion(kw, digits, rounding):
    initial = _num(kw, "initial_value", "pos")
    alpha = _num(kw, "coefficient_per_k")
    dt = _num(kw, "delta_t_k")
    mode = _choice(kw, "mode", ("linear", "area", "volume"), "linear")
    factor = {"linear": 1, "area": 2, "volume": 3}[mode]
    change = initial * factor * alpha * dt
    final = initial + change
    if final <= 0:
        raise StatsError("expansion would make the final value <= 0")
    unit = {"linear": "m", "area": "m^2", "volume": "m^3"}[mode]
    out = _result(change, unit, f"{mode} change", digits, rounding,
                  final_value=final, mode=mode)
    out["formatted"] += f", final = {_f(final, digits, rounding)} {unit}"
    return out


def _carnot(kw, digits, rounding):
    hot = _num(kw, "t_hot_k", "pos")
    cold = _num(kw, "t_cold_k", "nonneg")
    if cold >= hot:
        raise StatsError("t_cold_k must be < t_hot_k for a heat engine")
    eff = 1 - cold / hot
    out = _result(eff, "", "Carnot efficiency", digits, rounding,
                  efficiency_percent=eff * 100)
    out["formatted"] += f" ({_f(eff * 100, digits, rounding)}%)"
    return out


def _rms_speed(kw, digits, rounding):
    t = _num(kw, "temperature_k", "pos")
    present = _exactly(kw, ("molar_mass_kg_per_mol", "molecular_mass_kg"),
                       1, "rms_speed")
    if present[0] == "molar_mass_kg_per_mol":
        molar = _num(kw, "molar_mass_kg_per_mol", "pos")
        speed = math.sqrt(3 * R_GAS * t / molar)
    else:
        molecular = _num(kw, "molecular_mass_kg", "pos")
        speed = math.sqrt(3 * K_BOLTZMANN * t / molecular)
    return _result(speed, "m/s", "RMS speed", digits, rounding)


def _volumes(kw):
    return (_num(kw, "volume_initial_m3", "pos"),
            _num(kw, "volume_final_m3", "pos"))


def _isobaric_work(kw, digits, rounding):
    pressure = _num(kw, "pressure_pa", "pos")
    vi, vf = _volumes(kw)
    return _result(pressure * (vf - vi), "J", "work done by gas",
                   digits, rounding)


def _isothermal_work(kw, digits, rounding):
    moles = _num(kw, "moles", "pos")
    t = _num(kw, "temperature_k", "pos")
    vi, vf = _volumes(kw)
    return _result(moles * R_GAS * t * math.log(vf / vi), "J",
                   "work done by gas", digits, rounding)


def _gamma(kw):
    gamma = _num(kw, "gamma", "pos")
    if gamma <= 1:
        raise StatsError("gamma must be > 1")
    return gamma


def _adiabatic_temperature(kw, digits, rounding):
    gamma = _gamma(kw)
    t1 = _num(kw, "t_initial_k", "pos")
    vi, vf = _volumes(kw)
    return _result(t1 * (vi / vf) ** (gamma - 1), "K", "final temperature",
                   digits, rounding)


def _adiabatic_pressure(kw, digits, rounding):
    gamma = _gamma(kw)
    p1 = _num(kw, "pressure_initial_pa", "pos")
    vi, vf = _volumes(kw)
    return _result(p1 * (vi / vf) ** gamma, "Pa", "final pressure",
                   digits, rounding)


def _adiabatic_work(kw, digits, rounding):
    gamma = _gamma(kw)
    p1 = _num(kw, "pressure_initial_pa", "pos")
    p2 = _num(kw, "pressure_final_pa", "pos")
    vi, vf = _volumes(kw)
    return _result((p1 * vi - p2 * vf) / (gamma - 1), "J",
                   "work done by gas", digits, rounding)


def _stefan_boltzmann(kw, digits, rounding):
    t = _num(kw, "temperature_k", "nonneg")
    area = _num(kw, "area_m2", "pos", 1.0)
    emissivity = _num(kw, "emissivity", "nonneg", 1.0)
    if emissivity > 1:
        raise StatsError("emissivity must be 0..1")
    flux = emissivity * STEFAN_BOLTZMANN * t ** 4
    return _result(flux * area, "W", "radiated power", digits, rounding,
                   flux_w_per_m2=flux)


def _wien_peak(kw, digits, rounding):
    t = _num(kw, "temperature_k", "pos")
    wavelength = WIEN_B / t
    return _result(wavelength, "m", "peak wavelength", digits, rounding,
                   wavelength_nm=wavelength * 1e9)


# -------------------------------------------------------------------- waves
def _wave_speed(kw, digits, rounding):
    names = ("speed_m_per_s", "frequency_hz", "wavelength_m")
    _exactly(kw, names, 2, "wave_speed")
    vals = {n: _num(kw, n, "pos", None) for n in names}
    missing = next(n for n in names if vals[n] is None)
    v, f, lam = (vals[n] for n in names)
    if missing == "speed_m_per_s":
        vals[missing], unit, label = f * lam, "m/s", "wave speed"
    elif missing == "frequency_hz":
        vals[missing], unit, label = v / lam, "Hz", "frequency"
    else:
        vals[missing], unit, label = v / f, "m", "wavelength"
    return _result(vals[missing], unit, label, digits, rounding,
                   solved_for=missing, **vals)


def _period_frequency(kw, digits, rounding):
    present = _exactly(kw, ("period_s", "frequency_hz"), 1,
                       "period_frequency")
    if present[0] == "period_s":
        period = _num(kw, "period_s", "pos")
        frequency = 1 / period
        result, unit, label = frequency, "Hz", "frequency"
    else:
        frequency = _num(kw, "frequency_hz", "pos")
        period = 1 / frequency
        result, unit, label = period, "s", "period"
    return _result(result, unit, label, digits, rounding,
                   period_s=period, frequency_hz=frequency,
                   angular_frequency_rad_per_s=2 * math.pi * frequency)


def _doppler(kw, digits, rounding):
    f = _num(kw, "frequency_hz", "pos")
    v = _num(kw, "wave_speed_m_per_s", "pos")
    vs = _num(kw, "source_speed_toward_observer_m_per_s", "any", 0.0)
    vo = _num(kw, "observer_speed_toward_source_m_per_s", "any", 0.0)
    if v - vs <= 0:
        raise StatsError(
            "source approaching at/above wave speed: no finite observed "
            "frequency (shock regime)")
    if v + vo < 0:
        raise StatsError("observer receding faster than the wave: "
                         "wave never reaches the observer")
    observed = f * (v + vo) / (v - vs)
    return _result(observed, "Hz", "observed frequency", digits, rounding)


def _beat(kw, digits, rounding):
    f1 = _num(kw, "frequency1_hz", "pos")
    f2 = _num(kw, "frequency2_hz", "pos")
    return _result(abs(f1 - f2), "Hz", "beat frequency", digits, rounding)


def _standing_wave(kw, digits, rounding):
    kind = _choice(kw, "kind", ("string", "pipe_open", "pipe_closed"))
    length = _num(kw, "length_m", "pos")
    harmonic = _int(kw, "harmonic", 1, minimum=1)
    if "wave_speed_m_per_s" in kw:
        if "tension_n" in kw or "linear_density_kg_per_m" in kw:
            raise StatsError("give wave_speed_m_per_s or "
                             "tension_n+linear_density_kg_per_m, not both")
        speed = _num(kw, "wave_speed_m_per_s", "pos")
    elif kind == "string":
        tension = _num(kw, "tension_n", "pos")
        density = _num(kw, "linear_density_kg_per_m", "pos")
        speed = math.sqrt(tension / density)
    else:
        raise StatsError("wave_speed_m_per_s is required for a pipe")
    if kind == "pipe_closed":
        if harmonic % 2 == 0:
            raise StatsError("a closed pipe supports odd harmonics only")
        wavelength = 4 * length / harmonic
    else:
        wavelength = 2 * length / harmonic
    frequency = speed / wavelength
    return _result(frequency, "Hz", f"{kind} harmonic {harmonic} frequency",
                   digits, rounding, wavelength_m=wavelength,
                   wave_speed_m_per_s=speed, harmonic=harmonic, kind=kind)


def _sound_intensity(kw, digits, rounding):
    power = _num(kw, "power_w", "nonneg")
    present = _exactly(kw, ("distance_m", "area_m2"), 1, "sound_intensity")
    if present[0] == "distance_m":
        distance = _num(kw, "distance_m", "pos")
        intensity = power / (4 * math.pi * distance ** 2)
    else:
        intensity = power / _num(kw, "area_m2", "pos")
    return _result(intensity, "W/m^2", "intensity", digits, rounding)


def _decibel_level(kw, digits, rounding):
    intensity = _num(kw, "intensity_w_per_m2", "pos")
    reference = _num(kw, "reference_intensity_w_per_m2", "pos", 1e-12)
    level = 10 * math.log10(intensity / reference)
    return _result(level, "dB", "intensity level", digits, rounding)


def _intensity_from_decibel(kw, digits, rounding):
    level = _num(kw, "level_db")
    reference = _num(kw, "reference_intensity_w_per_m2", "pos", 1e-12)
    intensity = reference * 10 ** (level / 10)
    return _result(intensity, "W/m^2", "intensity", digits, rounding)


def _shm(kw, digits, rounding):
    amplitude = _num(kw, "amplitude_m", "nonneg")
    present = _exactly(
        kw, ("angular_frequency_rad_per_s", "frequency_hz", "period_s"),
        1, "shm")
    if present[0] == "angular_frequency_rad_per_s":
        omega = _num(kw, "angular_frequency_rad_per_s", "pos")
    elif present[0] == "frequency_hz":
        omega = 2 * math.pi * _num(kw, "frequency_hz", "pos")
    else:
        omega = 2 * math.pi / _num(kw, "period_s", "pos")
    time = _num(kw, "time_s", "nonneg", 0.0)
    phase = _num(kw, "phase_rad", "any", 0.0)
    arg = omega * time + phase
    x = amplitude * math.cos(arg)
    velocity = -amplitude * omega * math.sin(arg)
    acceleration = -omega ** 2 * x
    out = _result(x, "m", "displacement x", digits, rounding,
                  velocity_m_per_s=velocity,
                  acceleration_m_per_s2=acceleration,
                  angular_frequency_rad_per_s=omega,
                  frequency_hz=omega / (2 * math.pi),
                  period_s=2 * math.pi / omega,
                  max_speed_m_per_s=amplitude * omega,
                  max_acceleration_m_per_s2=amplitude * omega ** 2)
    out["formatted"] += (f", v = {_f(velocity, digits, rounding)} m/s, "
                         f"a = {_f(acceleration, digits, rounding)} m/s^2")
    return out


def _wave_displacement(kw, digits, rounding):
    amplitude = _num(kw, "amplitude_m", "nonneg")
    wavelength = _num(kw, "wavelength_m", "pos")
    frequency = _num(kw, "frequency_hz", "pos")
    position = _num(kw, "position_m", "any", 0.0)
    time = _num(kw, "time_s", "nonneg", 0.0)
    phase = _num(kw, "phase_rad", "any", 0.0)
    k = 2 * math.pi / wavelength
    omega = 2 * math.pi * frequency
    arg = k * position - omega * time + phase
    y = amplitude * math.sin(arg)
    return _result(y, "m", "displacement y", digits, rounding,
                   wave_number_rad_per_m=k,
                   angular_frequency_rad_per_s=omega,
                   wave_speed_m_per_s=frequency * wavelength,
                   particle_velocity_m_per_s=-amplitude * omega
                   * math.cos(arg))


# ------------------------------------------------------------------- optics
def _snell(kw, digits, rounding):
    n1 = _num(kw, "n1", "pos")
    n2 = _num(kw, "n2", "pos")
    present = _exactly(kw, ("angle1_deg", "angle2_deg"), 1, "snell")
    if present[0] == "angle1_deg":
        angle1 = _angle(kw, "angle1_deg", hi=90.0)
        sin2 = n1 * math.sin(math.radians(angle1)) / n2
        if sin2 > 1:
            raise StatsError(
                "total internal reflection: no transmitted ray "
                f"(critical angle {math.degrees(math.asin(n2 / n1)):.6g} "
                "degrees)" if n2 < n1 else
                "total internal reflection: no transmitted ray")
        angle2 = math.degrees(math.asin(sin2))
        result, label = angle2, "refracted angle"
    else:
        angle2 = _angle(kw, "angle2_deg", hi=90.0)
        sin1 = n2 * math.sin(math.radians(angle2)) / n1
        if sin1 > 1:
            raise StatsError("no incident angle produces that refracted "
                             "angle (would require sin > 1)")
        angle1 = math.degrees(math.asin(sin1))
        result, label = angle1, "incident angle"
    return _result(result, "degrees", label, digits, rounding,
                   angle1_deg=angle1, angle2_deg=angle2, n1=n1, n2=n2)


def _critical_angle(kw, digits, rounding):
    n1 = _num(kw, "n1", "pos")
    n2 = _num(kw, "n2", "pos")
    if n1 <= n2:
        raise StatsError("critical angle requires n1 > n2 "
                         "(going to a less dense medium)")
    return _result(math.degrees(math.asin(n2 / n1)), "degrees",
                   "critical angle", digits, rounding)


def _lens_mirror(kw, digits, rounding, mirror):
    focal = None
    if "focal_length_m" in kw and "radius_of_curvature_m" in kw:
        raise StatsError("give focal_length_m or radius_of_curvature_m, "
                         "not both")
    if "radius_of_curvature_m" in kw:
        if not mirror:
            raise StatsError("radius_of_curvature_m is for mirror, "
                             "not thin_lens")
        focal = _num(kw, "radius_of_curvature_m", "nonzero") / 2
    elif "focal_length_m" in kw:
        focal = _num(kw, "focal_length_m", "nonzero")
    do = _num(kw, "object_distance_m", "pos", None)
    di = _num(kw, "image_distance_m", "nonzero", None)
    known = sum(x is not None for x in (focal, do, di))
    if known != 2:
        raise StatsError("provide exactly 2 of focal_length_m"
                         + ("/radius_of_curvature_m" if mirror else "")
                         + ", object_distance_m, image_distance_m")
    if di is None:
        denom = 1 / focal - 1 / do
        if denom == 0:
            raise StatsError("object at the focal point: image at infinity")
        di = 1 / denom
        solved, result, label = "image_distance_m", di, "image distance"
    elif do is None:
        denom = 1 / focal - 1 / di
        if denom == 0:
            raise StatsError("image at the focal point: object at infinity")
        do = 1 / denom
        if do <= 0:
            raise StatsError("that focal/image pair needs a virtual object "
                             "(object_distance_m <= 0), not supported")
        solved, result, label = "object_distance_m", do, "object distance"
    else:
        denom = 1 / do + 1 / di
        if denom == 0:
            raise StatsError("object/image pair gives infinite focal length")
        focal = 1 / denom
        solved, result, label = "focal_length_m", focal, "focal length"
    magnification = -di / do
    kind = "mirror" if mirror else "lens"
    return _result(result, "m", label, digits, rounding,
                   solved_for=solved, focal_length_m=focal,
                   object_distance_m=do, image_distance_m=di,
                   magnification=magnification,
                   image_real=di > 0,
                   image_orientation=("inverted" if magnification < 0
                                      else "upright"),
                   kind=kind)


def _thin_lens(kw, digits, rounding):
    return _lens_mirror(kw, digits, rounding, mirror=False)


def _mirror(kw, digits, rounding):
    return _lens_mirror(kw, digits, rounding, mirror=True)


def _lens_power(kw, digits, rounding):
    present = _exactly(kw, ("focal_length_m", "power_diopters"), 1,
                       "lens_power")
    if present[0] == "focal_length_m":
        focal = _num(kw, "focal_length_m", "nonzero")
        power = 1 / focal
        return _result(power, "diopters", "lens power", digits, rounding,
                       focal_length_m=focal, power_diopters=power)
    power = _num(kw, "power_diopters", "nonzero")
    focal = 1 / power
    return _result(focal, "m", "focal length", digits, rounding,
                   focal_length_m=focal, power_diopters=power)


def _diffraction_angle(sin_theta, what):
    if abs(sin_theta) > 1:
        raise StatsError(f"{what}: order does not exist "
                         "(|sin(theta)| > 1)")
    return math.degrees(math.asin(sin_theta))


def _diffraction_grating(kw, digits, rounding):
    wavelength = _num(kw, "wavelength_m", "pos")
    order = _int(kw, "order", 1)
    present = _exactly(kw, ("grating_spacing_m", "lines_per_meter"), 1,
                       "diffraction_grating")
    if present[0] == "grating_spacing_m":
        spacing = _num(kw, "grating_spacing_m", "pos")
    else:
        spacing = 1 / _num(kw, "lines_per_meter", "pos")
    angle = _diffraction_angle(order * wavelength / spacing,
                               "diffraction_grating")
    return _result(angle, "degrees", f"grating order {order} angle",
                   digits, rounding, grating_spacing_m=spacing,
                   order=order)


def _single_slit(kw, digits, rounding):
    wavelength = _num(kw, "wavelength_m", "pos")
    width = _num(kw, "slit_width_m", "pos")
    order = _int(kw, "order", 1, nonzero=True)
    angle = _diffraction_angle(order * wavelength / width, "single_slit")
    return _result(angle, "degrees",
                   f"single-slit minimum {order} angle", digits, rounding,
                   order=order)


def _double_slit(kw, digits, rounding):
    wavelength = _num(kw, "wavelength_m", "pos")
    separation = _num(kw, "slit_separation_m", "pos")
    order = _int(kw, "order", 1)
    screen = _num(kw, "screen_distance_m", "pos", None)
    angle = _diffraction_angle(order * wavelength / separation,
                               "double_slit")
    extra = {"order": order}
    if screen is not None:
        extra["fringe_spacing_m"] = wavelength * screen / separation
        extra["position_m"] = screen * math.tan(math.radians(angle))
    out = _result(angle, "degrees", f"double-slit maximum {order} angle",
                  digits, rounding, **extra)
    if screen is not None:
        out["formatted"] += (
            f", fringe spacing = "
            f"{_f(extra['fringe_spacing_m'], digits, rounding)} m, "
            f"position = {_f(extra['position_m'], digits, rounding)} m")
    return out


# --------------------------------------------------------------- electricity
def _vir(kw, what):
    """Exactly two of voltage/current/resistance; returns (V, I, R, solved).

    The derived third may be None only for electric_power's V,I with I=0
    (infinite resistance); ohm rejects that case itself.
    """
    names = ("voltage_v", "current_a", "resistance_ohm")
    _exactly(kw, names, 2, what)
    voltage = _num(kw, "voltage_v", "any", None)
    current = _num(kw, "current_a", "any", None)
    resistance = _num(kw, "resistance_ohm", "nonneg", None)
    if voltage is None:
        return current * resistance, current, resistance, "voltage_v"
    if current is None:
        if resistance == 0:
            raise StatsError("current through 0 ohms is undefined/infinite")
        return voltage, voltage / resistance, resistance, "current_a"
    if current == 0:
        if voltage != 0:
            raise StatsError("nonzero voltage with zero current means "
                             "infinite resistance")
        return voltage, current, None, "resistance_ohm"
    resistance = voltage / current
    if resistance < 0:
        raise StatsError("voltage/current signs imply negative resistance")
    return voltage, current, resistance, "resistance_ohm"


def _ohm(kw, digits, rounding):
    voltage, current, resistance, solved = _vir(kw, "ohm")
    if resistance is None:
        raise StatsError("resistance is indeterminate for 0 V and 0 A")
    values = {"voltage_v": (voltage, "V", "voltage"),
              "current_a": (current, "A", "current"),
              "resistance_ohm": (resistance, "ohms", "resistance")}
    result, unit, label = values[solved]
    return _result(result, unit, label, digits, rounding,
                   solved_for=solved, voltage_v=voltage,
                   current_a=current, resistance_ohm=resistance)


def _electric_power(kw, digits, rounding):
    voltage, current, resistance, _ = _vir(kw, "electric_power")
    return _result(voltage * current, "W", "electric power", digits,
                   rounding, voltage_v=voltage, current_a=current,
                   resistance_ohm=resistance)


def _resistors_series(kw, digits, rounding):
    values = _list(kw, "resistances_ohm", "nonneg")
    return _result(sum(values), "ohms", "series resistance", digits,
                   rounding, count=len(values))


def _resistors_parallel(kw, digits, rounding):
    values = _list(kw, "resistances_ohm", "nonneg")
    if 0.0 in values:
        result = 0.0
    else:
        result = 1 / sum(1 / v for v in values)
    return _result(result, "ohms", "parallel resistance", digits, rounding,
                   count=len(values))


def _capacitors_series(kw, digits, rounding):
    values = _list(kw, "capacitances_f", "pos")
    return _result(1 / sum(1 / v for v in values), "F",
                   "series capacitance", digits, rounding,
                   count=len(values))


def _capacitors_parallel(kw, digits, rounding):
    values = _list(kw, "capacitances_f", "pos")
    return _result(sum(values), "F", "parallel capacitance", digits,
                   rounding, count=len(values))


def _rc_time_constant(kw, digits, rounding):
    resistance = _num(kw, "resistance_ohm", "pos")
    capacitance = _num(kw, "capacitance_f", "pos")
    tau = resistance * capacitance
    return _result(tau, "s", "RC time constant", digits, rounding,
                   half_life_s=tau * math.log(2))


def _rc_charge(kw, digits, rounding):
    capacitance = _num(kw, "capacitance_f", "pos")
    voltage = _num(kw, "voltage_v")
    time = _num(kw, "time_s", "nonneg")
    mode = _choice(kw, "mode", ("charging", "discharging"), "charging")
    present = _exactly(kw, ("resistance_ohm", "time_constant_s"), 1,
                       "rc_charge")
    resistance = None
    if present[0] == "resistance_ohm":
        resistance = _num(kw, "resistance_ohm", "pos")
        tau = resistance * capacitance
    else:
        tau = _num(kw, "time_constant_s", "pos")
    decay = math.exp(-time / tau)
    q_max = capacitance * voltage
    charge = q_max * (1 - decay) if mode == "charging" else q_max * decay
    extra = {"mode": mode, "time_constant_s": tau,
             "capacitor_voltage_v": charge / capacitance,
             "fraction_of_max": abs(charge / q_max) if q_max else 0.0}
    if resistance is not None:
        extra["current_a"] = (voltage / resistance) * decay
    return _result(charge, "C", "capacitor charge", digits, rounding,
                   **extra)


def _coulomb_force(kw, digits, rounding):
    q1 = _num(kw, "charge1_c", "nonzero")
    q2 = _num(kw, "charge2_c", "nonzero")
    distance = _num(kw, "distance_m", "pos")
    force = COULOMB_K * abs(q1 * q2) / distance ** 2
    return _result(force, "N", "Coulomb force magnitude", digits, rounding,
                   interaction=("repulsive" if q1 * q2 > 0 else "attractive"))


def _electric_field(kw, digits, rounding):
    charge = _num(kw, "charge_c")
    distance = _num(kw, "distance_m", "pos")
    return _result(COULOMB_K * charge / distance ** 2, "V/m",
                   "electric field (radial, outward +)", digits, rounding)


def _electric_potential(kw, digits, rounding):
    charge = _num(kw, "charge_c")
    distance = _num(kw, "distance_m", "pos")
    return _result(COULOMB_K * charge / distance, "V",
                   "electric potential", digits, rounding)


def _electric_potential_energy(kw, digits, rounding):
    q1 = _num(kw, "charge1_c")
    q2 = _num(kw, "charge2_c")
    distance = _num(kw, "distance_m", "pos")
    return _result(COULOMB_K * q1 * q2 / distance, "J",
                   "electric potential energy", digits, rounding)


def _capacitance_parallel_plate(kw, digits, rounding):
    area = _num(kw, "area_m2", "pos")
    separation = _num(kw, "separation_m", "pos")
    dielectric = _num(kw, "dielectric_constant", "pos", 1.0)
    return _result(dielectric * EPSILON_0 * area / separation, "F",
                   "capacitance", digits, rounding)


def _capacitor_charge(kw, digits, rounding):
    names = ("charge_c", "capacitance_f", "voltage_v")
    _exactly(kw, names, 2, "capacitor_charge")
    charge = _num(kw, "charge_c", "any", None)
    capacitance = _num(kw, "capacitance_f", "pos", None)
    voltage = _num(kw, "voltage_v", "any", None)
    if charge is None:
        charge = capacitance * voltage
        solved, result, unit, label = "charge_c", charge, "C", "charge"
    elif voltage is None:
        voltage = charge / capacitance
        solved, result, unit, label = "voltage_v", voltage, "V", "voltage"
    else:
        if voltage == 0:
            raise StatsError("capacitance is indeterminate/infinite "
                             "for that charge at 0 V")
        capacitance = charge / voltage
        if capacitance <= 0:
            raise StatsError("charge/voltage signs imply negative "
                             "capacitance")
        solved, result, unit, label = ("capacitance_f", capacitance, "F",
                                       "capacitance")
    return _result(result, unit, label, digits, rounding, solved_for=solved,
                   charge_c=charge, capacitance_f=capacitance,
                   voltage_v=voltage)


def _capacitor_energy(kw, digits, rounding):
    capacitance = _num(kw, "capacitance_f", "pos")
    present = _exactly(kw, ("voltage_v", "charge_c"), 1, "capacitor_energy")
    if present[0] == "voltage_v":
        voltage = _num(kw, "voltage_v")
        energy = 0.5 * capacitance * voltage ** 2
    else:
        charge = _num(kw, "charge_c")
        energy = charge ** 2 / (2 * capacitance)
    return _result(energy, "J", "capacitor energy", digits, rounding)


# ---------------------------------------------------------------- magnetism
def _lorentz_force(kw, digits, rounding):
    charge = _num(kw, "charge_c", "nonzero")
    speed = _num(kw, "speed_m_per_s", "nonneg")
    field = _num(kw, "magnetic_field_t", "nonneg")
    angle = _angle(kw, "angle_deg", 90.0)
    force = abs(charge) * speed * field * math.sin(math.radians(angle))
    return _result(force, "N", "Lorentz force magnitude", digits, rounding)


def _magnetic_force_wire(kw, digits, rounding):
    current = _num(kw, "current_a")
    length = _num(kw, "length_m", "pos")
    field = _num(kw, "magnetic_field_t", "nonneg")
    angle = _angle(kw, "angle_deg", 90.0)
    force = abs(current) * length * field * math.sin(math.radians(angle))
    return _result(force, "N", "magnetic force on wire", digits, rounding)


def _magnetic_field_wire(kw, digits, rounding):
    current = _num(kw, "current_a")
    distance = _num(kw, "distance_m", "pos")
    return _result(MU_0 * abs(current) / (2 * math.pi * distance), "T",
                   "magnetic field magnitude", digits, rounding)


def _solenoid_field(kw, digits, rounding):
    current = _num(kw, "current_a")
    if "turns_per_meter" in kw:
        if "turns" in kw or "length_m" in kw:
            raise StatsError("give turns_per_meter or turns+length_m, "
                             "not both")
        density = _num(kw, "turns_per_meter", "pos")
    else:
        turns = _int(kw, "turns", minimum=1)
        length = _num(kw, "length_m", "pos")
        density = turns / length
    return _result(MU_0 * density * abs(current), "T",
                   "solenoid field magnitude", digits, rounding,
                   turns_per_meter=density)


def _magnetic_flux(kw, digits, rounding):
    field = _num(kw, "magnetic_field_t")
    area = _num(kw, "area_m2", "pos")
    angle = _angle(kw, "angle_deg", 0.0)
    return _result(field * area * math.cos(math.radians(angle)), "Wb",
                   "magnetic flux", digits, rounding)


def _faraday_emf(kw, digits, rounding):
    dt = _num(kw, "delta_time_s", "pos")
    turns = _int(kw, "turns", 1, minimum=1)
    if "delta_flux_wb" in kw:
        if "flux_initial_wb" in kw or "flux_final_wb" in kw:
            raise StatsError("give delta_flux_wb or "
                             "flux_initial_wb+flux_final_wb, not both")
        delta = _num(kw, "delta_flux_wb")
    else:
        delta = (_num(kw, "flux_final_wb")
                 - _num(kw, "flux_initial_wb"))
    emf = -turns * delta / dt
    return _result(emf, "V", "induced EMF (signed)", digits, rounding,
                   magnitude_v=abs(emf), delta_flux_wb=delta, turns=turns)


def _motional_emf(kw, digits, rounding):
    field = _num(kw, "magnetic_field_t", "nonneg")
    length = _num(kw, "length_m", "pos")
    speed = _num(kw, "speed_m_per_s", "nonneg")
    angle = _angle(kw, "angle_deg", 90.0)
    return _result(field * length * speed
                   * math.sin(math.radians(angle)), "V", "motional EMF",
                   digits, rounding)


def _cyclotron_radius(kw, digits, rounding):
    mass = _num(kw, "mass_kg", "pos")
    speed = _num(kw, "speed_m_per_s", "nonneg")
    charge = _num(kw, "charge_c", "nonzero")
    field = _num(kw, "magnetic_field_t", "pos")
    radius = mass * speed / (abs(charge) * field)
    frequency = abs(charge) * field / (2 * math.pi * mass)
    return _result(radius, "m", "cyclotron radius", digits, rounding,
                   cyclotron_frequency_hz=frequency,
                   period_s=1 / frequency)


# ----------------------------------------------------------------- circuits
def _reactances(kw, frequency):
    xl = xc = None
    if "inductance_h" in kw:
        xl = 2 * math.pi * frequency * _num(kw, "inductance_h", "pos")
    if "capacitance_f" in kw:
        xc = 1 / (2 * math.pi * frequency
                  * _num(kw, "capacitance_f", "pos"))
    return xl, xc


def _reactance(kw, digits, rounding):
    frequency = _num(kw, "frequency_hz", "pos")
    if "inductance_h" not in kw and "capacitance_f" not in kw:
        raise StatsError("reactance requires inductance_h and/or "
                         "capacitance_f")
    xl, xc = _reactances(kw, frequency)
    net = (xl or 0.0) - (xc or 0.0)
    return _result(net, "ohms", "net reactance XL-XC", digits, rounding,
                   inductive_reactance_ohm=xl,
                   capacitive_reactance_ohm=xc)


def _ac_impedance(kw, digits, rounding):
    resistance = _num(kw, "resistance_ohm", "nonneg", 0.0)
    has_reactive = "inductance_h" in kw or "capacitance_f" in kw
    if resistance == 0 and not has_reactive:
        raise StatsError("ac_impedance requires resistance_ohm, "
                         "inductance_h, or capacitance_f")
    if has_reactive:
        frequency = _num(kw, "frequency_hz", "pos")
    else:
        frequency = _num(kw, "frequency_hz", "pos", None)
    xl, xc = (_reactances(kw, frequency) if has_reactive else (None, None))
    net = (xl or 0.0) - (xc or 0.0)
    impedance = math.hypot(resistance, net)
    voltage = _num(kw, "voltage_rms_v", "nonneg", None)
    if impedance == 0 and voltage:
        raise StatsError("zero series impedance at resonance: ideal "
                         "current is infinite")
    phase = math.degrees(math.atan2(net, resistance)) if impedance else 0.0
    extra = {"resistance_ohm": resistance,
             "inductive_reactance_ohm": xl,
             "capacitive_reactance_ohm": xc,
             "net_reactance_ohm": net, "phase_deg": phase,
             "power_factor": (resistance / impedance if impedance else None)}
    if voltage is not None:
        current = voltage / impedance if impedance else 0.0
        extra.update(
            current_rms_a=current,
            average_power_w=current ** 2 * resistance,
            apparent_power_va=voltage * current,
            reactive_power_var=current ** 2 * net)
    out = _result(impedance, "ohms", "series impedance |Z|", digits,
                  rounding, **extra)
    out["formatted"] += f", phase = {_f(phase, digits, rounding)} degrees"
    if voltage is not None:
        out["formatted"] += (f", I_rms = "
                             f"{_f(extra['current_rms_a'], digits, rounding)}"
                             " A")
    return out


def _resonance_frequency(kw, digits, rounding):
    inductance = _num(kw, "inductance_h", "pos")
    capacitance = _num(kw, "capacitance_f", "pos")
    resistance = _num(kw, "resistance_ohm", "pos", None)
    omega = 1 / math.sqrt(inductance * capacitance)
    frequency = omega / (2 * math.pi)
    extra = {"angular_frequency_rad_per_s": omega,
             "period_s": 1 / frequency}
    if resistance is not None:
        q = math.sqrt(inductance / capacitance) / resistance
        extra["q_factor"] = q
        extra["bandwidth_hz"] = frequency / q
    return _result(frequency, "Hz", "resonance frequency", digits,
                   rounding, **extra)


def _rms_value(kw, digits, rounding):
    present = _exactly(kw, ("peak", "rms", "peak_to_peak"), 1, "rms_value")
    name = present[0]
    value = _num(kw, name, "nonneg")
    if name == "peak":
        peak, rms = value, value / math.sqrt(2)
        result, label = rms, "RMS value"
    elif name == "rms":
        rms, peak = value, value * math.sqrt(2)
        result, label = peak, "peak value"
    else:
        peak = value / 2
        rms = peak / math.sqrt(2)
        result, label = rms, "RMS value"
    return _result(result, "", label, digits, rounding,
                   peak=peak, rms=rms, peak_to_peak=2 * peak)


def _transformer(kw, digits, rounding):
    primary_voltage = _num(kw, "primary_voltage_v")
    if "turns_ratio" in kw:
        if "turns_primary" in kw or "turns_secondary" in kw:
            raise StatsError("give turns_ratio or "
                             "turns_primary+turns_secondary, not both")
        ratio = _num(kw, "turns_ratio", "pos")
    else:
        primary_turns = _int(kw, "turns_primary", minimum=1)
        secondary_turns = _int(kw, "turns_secondary", minimum=1)
        ratio = secondary_turns / primary_turns
    primary_current = _num(kw, "primary_current_a", "any", None)
    secondary_voltage = primary_voltage * ratio
    extra = {"turns_ratio": ratio,
             "primary_voltage_v": primary_voltage,
             "secondary_voltage_v": secondary_voltage}
    if primary_current is not None:
        extra["primary_current_a"] = primary_current
        extra["secondary_current_a"] = primary_current / ratio
        extra["power_va"] = abs(primary_voltage * primary_current)
    return _result(secondary_voltage, "V", "secondary voltage", digits,
                   rounding, **extra)


def _ac_power(kw, digits, rounding):
    voltage = _num(kw, "voltage_rms_v", "nonneg")
    current = _num(kw, "current_rms_a", "nonneg")
    present = _exactly(kw, ("phase_deg", "power_factor"), 1, "ac_power")
    apparent = voltage * current
    if present[0] == "phase_deg":
        phase = _num(kw, "phase_deg")
        if not -180 <= phase <= 180:
            raise StatsError("phase_deg must be -180..180")
        power_factor = math.cos(math.radians(phase))
        reactive = apparent * math.sin(math.radians(phase))
    else:
        power_factor = _num(kw, "power_factor")
        if not -1 <= power_factor <= 1:
            raise StatsError("power_factor must be -1..1")
        phase = None
        reactive = math.sqrt(max(apparent ** 2
                                 - (apparent * power_factor) ** 2, 0.0))
    average = apparent * power_factor
    return _result(average, "W", "average power", digits, rounding,
                   apparent_power_va=apparent,
                   reactive_power_var=reactive,
                   power_factor=power_factor, phase_deg=phase)


_HANDLERS = {
    # thermo
    "ideal_gas": _ideal_gas, "heat": _heat, "latent_heat": _latent_heat,
    "thermal_expansion": _thermal_expansion,
    "carnot_efficiency": _carnot, "rms_speed": _rms_speed,
    "isobaric_work": _isobaric_work, "isothermal_work": _isothermal_work,
    "adiabatic_temperature": _adiabatic_temperature,
    "adiabatic_pressure": _adiabatic_pressure,
    "adiabatic_work": _adiabatic_work,
    "stefan_boltzmann": _stefan_boltzmann, "wien_peak": _wien_peak,
    # waves
    "wave_speed": _wave_speed, "period_frequency": _period_frequency,
    "doppler": _doppler, "beat_frequency": _beat,
    "standing_wave": _standing_wave, "sound_intensity": _sound_intensity,
    "decibel_level": _decibel_level,
    "intensity_from_decibel": _intensity_from_decibel, "shm": _shm,
    "wave_displacement": _wave_displacement,
    # optics
    "snell": _snell, "critical_angle": _critical_angle,
    "thin_lens": _thin_lens, "mirror": _mirror,
    "lens_power": _lens_power,
    "diffraction_grating": _diffraction_grating,
    "single_slit": _single_slit, "double_slit": _double_slit,
    # electricity
    "ohm": _ohm, "electric_power": _electric_power,
    "resistors_series": _resistors_series,
    "resistors_parallel": _resistors_parallel,
    "capacitors_series": _capacitors_series,
    "capacitors_parallel": _capacitors_parallel,
    "rc_time_constant": _rc_time_constant, "rc_charge": _rc_charge,
    "coulomb_force": _coulomb_force, "electric_field": _electric_field,
    "electric_potential": _electric_potential,
    "electric_potential_energy": _electric_potential_energy,
    "capacitance_parallel_plate": _capacitance_parallel_plate,
    "capacitor_charge": _capacitor_charge,
    "capacitor_energy": _capacitor_energy,
    # magnetism
    "lorentz_force": _lorentz_force,
    "magnetic_force_wire": _magnetic_force_wire,
    "magnetic_field_wire": _magnetic_field_wire,
    "solenoid_field": _solenoid_field, "magnetic_flux": _magnetic_flux,
    "faraday_emf": _faraday_emf, "motional_emf": _motional_emf,
    "cyclotron_radius": _cyclotron_radius,
    # AC circuits
    "reactance": _reactance, "ac_impedance": _ac_impedance,
    "resonance_frequency": _resonance_frequency, "rms_value": _rms_value,
    "transformer": _transformer, "ac_power": _ac_power,
}

OPS = tuple(_HANDLERS)

__all__ = ["physics_em", "OPS", "StatsError"]


def physics_em(op, digits=None, rounding="half_even", **kw):
    """Dispatch one physics op; see the module docstring for parameters."""
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if digits is not None:
        _f(0.0, digits, rounding)  # validate digits even for int results
    if not isinstance(op, str) or op not in _HANDLERS:
        raise StatsError(
            f"unknown physics_em op: {op!r}; ops: {', '.join(OPS)}")
    try:
        out = _HANDLERS[op](kw, digits, rounding)
    except StatsError:
        raise
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise StatsError(str(exc) or type(exc).__name__)
    if kw:
        raise StatsError(
            f"unknown parameter(s) for {op}: {', '.join(sorted(kw))}")
    _check_finite(out)
    return out


def _check_finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise StatsError("result is not finite")
    if isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite(item)
