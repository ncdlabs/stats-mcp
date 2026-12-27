#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_physics_em -v"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from physics_em import OPS, StatsError, physics_em  # noqa: E402


def p(op, **kw):
    return physics_em(op, **kw)


class Thermo(unittest.TestCase):
    def test_ideal_gas_solves_each_variable(self):
        # 1 mol at 273.15 K, 101325 Pa occupies 22.414 L.
        r = p("ideal_gas", pressure_pa=101325, moles=1, temperature_k=273.15)
        self.assertEqual(r["solved_for"], "volume_m3")
        self.assertAlmostEqual(r["result"], 0.02241397, places=8)
        self.assertIn("m^3", r["formatted"])
        r = p("ideal_gas", volume_m3=r["result"], moles=1,
              temperature_k=273.15)
        self.assertAlmostEqual(r["result"], 101325, places=4)
        r = p("ideal_gas", pressure_pa=101325, volume_m3=0.02241397,
              temperature_k=273.15)
        self.assertAlmostEqual(r["result"], 1.0, places=5)
        r = p("ideal_gas", pressure_pa=101325, volume_m3=0.02241397, moles=1)
        self.assertAlmostEqual(r["result"], 273.15, places=3)
        with self.assertRaises(StatsError):  # all four: nothing to solve
            p("ideal_gas", pressure_pa=1, volume_m3=1, moles=1,
              temperature_k=1)
        with self.assertRaises(StatsError):  # negative temperature
            p("ideal_gas", pressure_pa=1, volume_m3=1, temperature_k=-5)

    def test_heat_and_latent(self):
        r = p("heat", mass_kg=2, specific_heat_j_per_kg_k=4184,
              delta_t_k=10)
        self.assertEqual(r["result"], 83680.0)
        r = p("heat", mass_kg=1, specific_heat_j_per_kg_k=4184,
              t_initial_k=293.15, t_final_k=283.15)
        self.assertAlmostEqual(r["result"], -41840.0)  # cooling: negative
        self.assertEqual(p("latent_heat", mass_kg=0.5,
                           latent_heat_j_per_kg=334000)["result"], 167000.0)

    def test_thermal_expansion(self):
        r = p("thermal_expansion", initial_value=2,
              coefficient_per_k=12e-6, delta_t_k=50)  # steel rail
        self.assertAlmostEqual(r["result"], 0.0012, places=9)
        self.assertAlmostEqual(r["final_value"], 2.0012, places=9)
        r = p("thermal_expansion", initial_value=1,
              coefficient_per_k=12e-6, delta_t_k=50, mode="volume")
        self.assertAlmostEqual(r["result"], 0.0018, places=9)
        with self.assertRaises(StatsError):
            p("thermal_expansion", initial_value=1, coefficient_per_k=1e-5,
              delta_t_k=10, mode="diagonal")

    def test_carnot(self):
        r = p("carnot_efficiency", t_hot_k=600, t_cold_k=300)
        self.assertEqual(r["result"], 0.5)
        self.assertEqual(r["efficiency_percent"], 50.0)
        self.assertIn("50", r["formatted"])
        r = p("carnot_efficiency", t_hot_k=400, t_cold_k=300, digits=2)
        self.assertIn("25.00%", r["formatted"])
        with self.assertRaises(StatsError):
            p("carnot_efficiency", t_hot_k=300, t_cold_k=300)

    def test_rms_speed(self):
        # N2 (M=28 g/mol) at 300 K: ~517 m/s.
        r = p("rms_speed", temperature_k=300, molar_mass_kg_per_mol=0.028)
        self.assertAlmostEqual(r["result"], 516.96, places=2)
        # Same via molecular mass: 0.028/N_A.
        r2 = p("rms_speed", temperature_k=300,
               molecular_mass_kg=0.028 / 6.02214076e23)
        self.assertAlmostEqual(r["result"], r2["result"], places=6)

    def test_pv_work(self):
        self.assertAlmostEqual(p("isobaric_work", pressure_pa=100000,
                           volume_initial_m3=0.01,
                           volume_final_m3=0.03)["result"], 2000.0, places=6)
        # nRT ln2 at 300 K, 1 mol.
        r = p("isothermal_work", moles=1, temperature_k=300,
              volume_initial_m3=0.01, volume_final_m3=0.02)
        self.assertAlmostEqual(r["result"], 1728.94, places=2)
        r = p("isothermal_work", moles=1, temperature_k=300,
              volume_initial_m3=0.02, volume_final_m3=0.01)
        self.assertAlmostEqual(r["result"], -1728.94, places=2)

    def test_adiabatic_relations(self):
        # Halving the volume, gamma=1.4: T x 2^0.4, P x 2^1.4.
        r = p("adiabatic_temperature", gamma=1.4, t_initial_k=300,
              volume_initial_m3=0.02, volume_final_m3=0.01)
        self.assertAlmostEqual(r["result"], 395.85, places=2)
        r = p("adiabatic_pressure", gamma=1.4, pressure_initial_pa=100000,
              volume_initial_m3=0.02, volume_final_m3=0.01)
        self.assertAlmostEqual(r["result"], 263901.6, places=1)
        # W = (P1V1-P2V2)/(gamma-1) with the states above.
        r = p("adiabatic_work", gamma=1.4, pressure_initial_pa=100000,
              volume_initial_m3=0.02, pressure_final_pa=263901.58,
              volume_final_m3=0.01)
        self.assertAlmostEqual(r["result"], -1597.54, places=1)
        with self.assertRaises(StatsError):
            p("adiabatic_temperature", gamma=1, t_initial_k=300,
              volume_initial_m3=0.02, volume_final_m3=0.01)

    def test_radiation(self):
        r = p("stefan_boltzmann", temperature_k=1000)  # 1 m^2 blackbody
        self.assertAlmostEqual(r["result"], 56703.7, places=1)
        r = p("stefan_boltzmann", temperature_k=1000, area_m2=2,
              emissivity=0.5)
        self.assertAlmostEqual(r["result"], 56703.7, places=1)
        with self.assertRaises(StatsError):
            p("stefan_boltzmann", temperature_k=1000, emissivity=1.5)
        r = p("wien_peak", temperature_k=5778)  # the Sun: green, ~502 nm
        self.assertAlmostEqual(r["wavelength_nm"], 501.5, places=1)
        self.assertAlmostEqual(r["result"], 5.015e-7, places=10)


class Waves(unittest.TestCase):
    def test_wave_speed_and_period(self):
        r = p("wave_speed", frequency_hz=440, wavelength_m=0.78)
        self.assertAlmostEqual(r["result"], 343.2, places=9)
        r = p("wave_speed", speed_m_per_s=343.2, frequency_hz=440)
        self.assertAlmostEqual(r["result"], 0.78, places=9)
        r = p("period_frequency", frequency_hz=440)
        self.assertAlmostEqual(r["result"], 1 / 440, places=12)
        self.assertAlmostEqual(r["angular_frequency_rad_per_s"],
                               2 * math.pi * 440, places=9)
        r = p("period_frequency", period_s=0.5)
        self.assertEqual(r["result"], 2.0)

    def test_doppler(self):
        # Source approaching at 34.3 m/s in 343 m/s air: 440 -> 488.9 Hz.
        r = p("doppler", frequency_hz=440, wave_speed_m_per_s=343,
              source_speed_toward_observer_m_per_s=34.3)
        self.assertAlmostEqual(r["result"], 488.889, places=3)
        # Observer approaching instead: 440 -> 484 Hz (not symmetric).
        r = p("doppler", frequency_hz=440, wave_speed_m_per_s=343,
              observer_speed_toward_source_m_per_s=34.3)
        self.assertAlmostEqual(r["result"], 484.0, places=9)
        # Receding source lowers the pitch.
        r = p("doppler", frequency_hz=440, wave_speed_m_per_s=343,
              source_speed_toward_observer_m_per_s=-34.3)
        self.assertAlmostEqual(r["result"], 400.0, places=9)
        with self.assertRaises(StatsError):  # supersonic approach
            p("doppler", frequency_hz=440, wave_speed_m_per_s=343,
              source_speed_toward_observer_m_per_s=343)

    def test_beat_and_standing(self):
        self.assertEqual(p("beat_frequency", frequency1_hz=440,
                           frequency2_hz=444)["result"], 4.0)
        r = p("standing_wave", kind="string", length_m=0.5,
              wave_speed_m_per_s=200, harmonic=3)
        self.assertEqual(r["result"], 600.0)
        self.assertAlmostEqual(r["wavelength_m"], 1 / 3, places=12)
        # String from tension: sqrt(100/0.01)=100 m/s, L=0.5 -> f1=100 Hz.
        r = p("standing_wave", kind="string", length_m=0.5, tension_n=100,
              linear_density_kg_per_m=0.01)
        self.assertEqual(r["result"], 100.0)
        r = p("standing_wave", kind="pipe_closed", length_m=0.25,
              wave_speed_m_per_s=343, harmonic=3)
        self.assertEqual(r["result"], 1029.0)
        with self.assertRaises(StatsError):  # even harmonic, closed pipe
            p("standing_wave", kind="pipe_closed", length_m=0.25,
              wave_speed_m_per_s=343, harmonic=2)
        r = p("standing_wave", kind="pipe_open", length_m=0.5,
              wave_speed_m_per_s=343)
        self.assertEqual(r["result"], 343.0)

    def test_intensity_decibel(self):
        r = p("sound_intensity", power_w=1, distance_m=1)
        self.assertAlmostEqual(r["result"], 0.0795775, places=7)
        self.assertEqual(p("decibel_level",
                           intensity_w_per_m2=1e-6)["result"], 60.0)
        self.assertEqual(p("decibel_level",
                           intensity_w_per_m2=1e-12)["result"], 0.0)
        r = p("intensity_from_decibel", level_db=60)
        self.assertAlmostEqual(r["result"], 1e-6, places=15)
        with self.assertRaises(StatsError):
            p("decibel_level", intensity_w_per_m2=0)

    def test_shm_and_wave_displacement(self):
        r = p("shm", amplitude_m=2, angular_frequency_rad_per_s=3)
        self.assertEqual(r["result"], 2.0)          # x(0) = A
        self.assertEqual(r["velocity_m_per_s"], 0.0)
        self.assertEqual(r["acceleration_m_per_s2"], -18.0)
        self.assertEqual(r["max_speed_m_per_s"], 6.0)
        # Quarter period later x = 0, v = -A omega.
        r = p("shm", amplitude_m=2, frequency_hz=1, time_s=0.25)
        self.assertAlmostEqual(r["result"], 0.0, places=12)
        self.assertAlmostEqual(r["velocity_m_per_s"], -4 * math.pi,
                               places=12)
        # y = A sin(kx - wt): at x=lambda/4, t=0 -> y = A.
        r = p("wave_displacement", amplitude_m=0.1, wavelength_m=2,
              frequency_hz=5, position_m=0.5)
        self.assertAlmostEqual(r["result"], 0.1, places=12)
        self.assertEqual(r["wave_speed_m_per_s"], 10.0)


class Optics(unittest.TestCase):
    def test_snell_and_critical(self):
        # Air -> water (n=1.333) at 45 degrees: ~32.0 degrees.
        r = p("snell", n1=1, n2=1.333, angle1_deg=45)
        self.assertAlmostEqual(r["result"], 32.04, places=2)
        r2 = p("snell", n1=1, n2=1.333, angle2_deg=r["result"])
        self.assertAlmostEqual(r2["result"], 45.0, places=9)
        r = p("critical_angle", n1=1.333, n2=1)
        self.assertAlmostEqual(r["result"], 48.61, places=2)
        with self.assertRaises(StatsError):  # past critical: TIR
            p("snell", n1=1.333, n2=1, angle1_deg=60)
        with self.assertRaises(StatsError):
            p("critical_angle", n1=1, n2=1.333)

    def test_thin_lens_and_mirror(self):
        r = p("thin_lens", focal_length_m=0.1, object_distance_m=0.3)
        self.assertAlmostEqual(r["result"], 0.15, places=12)
        self.assertAlmostEqual(r["magnification"], -0.5, places=12)
        self.assertTrue(r["image_real"])
        self.assertEqual(r["image_orientation"], "inverted")
        # Solve focal length back.
        r = p("thin_lens", object_distance_m=0.3, image_distance_m=0.15)
        self.assertAlmostEqual(r["result"], 0.1, places=12)
        # Object inside focal length: virtual, upright, magnified.
        r = p("thin_lens", focal_length_m=0.1, object_distance_m=0.05)
        self.assertAlmostEqual(r["result"], -0.1, places=12)
        self.assertAlmostEqual(r["magnification"], 2.0, places=12)
        self.assertFalse(r["image_real"])
        # Concave mirror R=0.4 (f=0.2), object at 0.6 -> image 0.3.
        r = p("mirror", radius_of_curvature_m=0.4, object_distance_m=0.6)
        self.assertAlmostEqual(r["result"], 0.3, places=12)
        self.assertAlmostEqual(r["magnification"], -0.5, places=12)
        with self.assertRaises(StatsError):  # object at focal point
            p("thin_lens", focal_length_m=0.1, object_distance_m=0.1)

    def test_lens_power(self):
        r = p("lens_power", focal_length_m=0.25)
        self.assertEqual(r["result"], 4.0)
        self.assertIn("diopters", r["formatted"])
        self.assertEqual(p("lens_power", power_diopters=-2)["result"], -0.5)

    def test_diffraction_and_interference(self):
        # 1000 lines/mm, 500 nm, first order: sin = 0.5 -> 30 degrees.
        r = p("diffraction_grating", wavelength_m=500e-9,
              lines_per_meter=1e6)
        self.assertAlmostEqual(r["result"], 30.0, places=9)
        with self.assertRaises(StatsError):  # third order cannot exist
            p("diffraction_grating", wavelength_m=500e-9,
              lines_per_meter=1e6, order=3)
        # Single slit a=5 um, 500 nm: first minimum asin(0.1)=5.739 deg.
        r = p("single_slit", wavelength_m=500e-9, slit_width_m=5e-6)
        self.assertAlmostEqual(r["result"], 5.739, places=3)
        # Double slit: 600 nm, d=0.25 mm, screen 1 m -> spacing 2.4 mm.
        r = p("double_slit", wavelength_m=600e-9, slit_separation_m=2.5e-4,
              order=2, screen_distance_m=1)
        self.assertAlmostEqual(r["fringe_spacing_m"], 0.0024, places=12)
        self.assertAlmostEqual(r["position_m"], 0.0048, places=6)
        self.assertAlmostEqual(r["result"], 0.275, places=3)


class Electricity(unittest.TestCase):
    def test_ohm_and_power(self):
        r = p("ohm", voltage_v=12, resistance_ohm=4)
        self.assertEqual(r["result"], 3.0)
        self.assertEqual(r["unit"], "A")
        self.assertEqual(p("ohm", current_a=3,
                           resistance_ohm=4)["result"], 12.0)
        self.assertEqual(p("ohm", voltage_v=12, current_a=3)["result"], 4.0)
        self.assertEqual(p("electric_power", voltage_v=12,
                           current_a=3)["result"], 36.0)
        r = p("electric_power", current_a=3, resistance_ohm=4)
        self.assertEqual((r["result"], r["voltage_v"]), (36.0, 12.0))
        with self.assertRaises(StatsError):
            p("ohm", voltage_v=12, current_a=0)
        with self.assertRaises(StatsError):
            p("ohm", voltage_v=12, resistance_ohm=-4)

    def test_series_parallel(self):
        self.assertEqual(p("resistors_series",
                           resistances_ohm=[10, 20, 30])["result"], 60.0)
        self.assertEqual(p("resistors_parallel",
                           resistances_ohm=[10, 10])["result"], 5.0)
        self.assertEqual(p("resistors_parallel",
                           resistances_ohm=[10, 0])["result"], 0.0)
        self.assertAlmostEqual(p("capacitors_series",
                                 capacitances_f=[2e-6, 2e-6])["result"],
                               1e-6, places=15)
        self.assertAlmostEqual(p("capacitors_parallel",
                                 capacitances_f=[2e-6, 1e-6])["result"],
                               3e-6, places=15)
        with self.assertRaises(StatsError):
            p("capacitors_series", capacitances_f=[2e-6, 0])
        with self.assertRaises(StatsError):
            p("resistors_series", resistances_ohm=[])

    def test_rc(self):
        r = p("rc_time_constant", resistance_ohm=1000, capacitance_f=1e-3)
        self.assertEqual(r["result"], 1.0)
        self.assertAlmostEqual(r["half_life_s"], math.log(2), places=12)
        # Charging: after one tau, 63.2% of CV = 0.01 C max.
        r = p("rc_charge", capacitance_f=1e-3, voltage_v=10,
              resistance_ohm=1000, time_s=1)
        self.assertAlmostEqual(r["result"], 0.0063212, places=7)
        self.assertAlmostEqual(r["fraction_of_max"], 0.63212, places=5)
        # Discharging: after one tau, 36.8% remains.
        r = p("rc_charge", capacitance_f=1e-3, voltage_v=10,
              time_constant_s=1, time_s=1, mode="discharging")
        self.assertAlmostEqual(r["result"], 0.0036788, places=7)
        r = p("rc_charge", capacitance_f=1e-3, voltage_v=10,
              resistance_ohm=1000, time_s=0)
        self.assertEqual(r["result"], 0.0)
        self.assertEqual(r["current_a"], 0.01)

    def test_coulomb_field_potential(self):
        # Two 1 uC charges 10 cm apart: ~0.899 N repulsive.
        r = p("coulomb_force", charge1_c=1e-6, charge2_c=1e-6,
              distance_m=0.1)
        self.assertAlmostEqual(r["result"], 0.898755, places=6)
        self.assertEqual(r["interaction"], "repulsive")
        r = p("coulomb_force", charge1_c=1e-6, charge2_c=-1e-6,
              distance_m=0.1)
        self.assertEqual(r["interaction"], "attractive")
        r = p("electric_field", charge_c=1e-6, distance_m=0.1)
        self.assertAlmostEqual(r["result"], 898755.0, places=0)
        r = p("electric_field", charge_c=-1e-6, distance_m=0.1)
        self.assertAlmostEqual(r["result"], -898755.0, places=0)
        r = p("electric_potential", charge_c=1e-6, distance_m=0.1)
        self.assertAlmostEqual(r["result"], 89875.5, places=1)
        r = p("electric_potential_energy", charge1_c=1e-6, charge2_c=1e-6,
              distance_m=0.1)
        self.assertAlmostEqual(r["result"], 0.0898755, places=7)

    def test_capacitance_and_energy(self):
        # A=0.01 m^2, d=1 mm, vacuum: eps0*A/d = 88.5 pF.
        r = p("capacitance_parallel_plate", area_m2=0.01,
              separation_m=0.001)
        self.assertAlmostEqual(r["result"], 8.8541878128e-11, places=20)
        r = p("capacitance_parallel_plate", area_m2=0.01,
              separation_m=0.001, dielectric_constant=5)
        self.assertAlmostEqual(r["result"], 5 * 8.8541878128e-11, places=20)
        r = p("capacitor_charge", capacitance_f=2e-6, voltage_v=10)
        self.assertAlmostEqual(r["result"], 2e-5, places=15)
        r = p("capacitor_energy", capacitance_f=2e-6, voltage_v=10)
        self.assertAlmostEqual(r["result"], 1e-4, places=15)
        r = p("capacitor_energy", capacitance_f=2e-6, charge_c=2e-5)
        self.assertAlmostEqual(r["result"], 1e-4, places=15)


class Magnetism(unittest.TestCase):
    def test_lorentz_and_wire_force(self):
        r = p("lorentz_force", charge_c=1.6e-19, speed_m_per_s=1e6,
              magnetic_field_t=1)
        self.assertAlmostEqual(r["result"], 1.6e-13, places=25)
        r = p("lorentz_force", charge_c=-1.6e-19, speed_m_per_s=1e6,
              magnetic_field_t=1, angle_deg=30)
        self.assertAlmostEqual(r["result"], 0.8e-13, places=25)
        r = p("magnetic_force_wire", current_a=5, length_m=2,
              magnetic_field_t=0.5)
        self.assertEqual(r["result"], 5.0)
        r = p("motional_emf", magnetic_field_t=0.5, length_m=2,
              speed_m_per_s=3)
        self.assertEqual(r["result"], 3.0)

    def test_fields_flux_faraday(self):
        # 10 A at 5 cm: B = 2e-7 * 10 / 0.05 = 40 uT.
        r = p("magnetic_field_wire", current_a=10, distance_m=0.05)
        self.assertAlmostEqual(r["result"], 4e-5, places=12)
        # Solenoid 1000 turns/m, 2 A: mu0*2000 = 2.513 mT.
        r = p("solenoid_field", current_a=2, turns_per_meter=1000)
        self.assertAlmostEqual(r["result"], 0.00251327, places=8)
        r2 = p("solenoid_field", current_a=2, turns=500, length_m=0.5)
        self.assertAlmostEqual(r["result"], r2["result"], places=15)
        r = p("magnetic_flux", magnetic_field_t=2, area_m2=0.5,
              angle_deg=60)
        self.assertAlmostEqual(r["result"], 0.5, places=12)
        # 100 turns, flux up 0.01 Wb in 0.1 s: EMF = -10 V.
        r = p("faraday_emf", turns=100, delta_flux_wb=0.01,
              delta_time_s=0.1)
        self.assertEqual(r["result"], -10.0)
        self.assertEqual(r["magnitude_v"], 10.0)
        r = p("faraday_emf", flux_initial_wb=0.02, flux_final_wb=0.01,
              delta_time_s=0.1)
        self.assertAlmostEqual(r["result"], 0.1, places=12)

    def test_cyclotron(self):
        # Proton at 1e6 m/s in 1 T: r ~ 1.04 cm.
        r = p("cyclotron_radius", mass_kg=1.67262192e-27,
              speed_m_per_s=1e6, charge_c=1.602176634e-19,
              magnetic_field_t=1)
        self.assertAlmostEqual(r["result"], 0.010440, places=6)
        self.assertAlmostEqual(r["cyclotron_frequency_hz"], 1.524e7,
                               delta=1e4)


class Circuits(unittest.TestCase):
    def test_reactance(self):
        # 60 Hz, L=0.1 H: XL = 2 pi 60 0.1 = 37.70 ohms.
        r = p("reactance", frequency_hz=60, inductance_h=0.1)
        self.assertAlmostEqual(r["result"], 37.699, places=3)
        self.assertAlmostEqual(r["inductive_reactance_ohm"], 37.699,
                               places=3)
        self.assertIsNone(r["capacitive_reactance_ohm"])
        # 60 Hz, C=100 uF: XC = 26.53 ohms, net negative.
        r = p("reactance", frequency_hz=60, capacitance_f=1e-4)
        self.assertAlmostEqual(r["capacitive_reactance_ohm"], 26.526,
                               places=3)
        self.assertAlmostEqual(r["result"], -26.526, places=3)

    def test_resonance(self):
        # L=10 mH, C=100 uF: f0 = 1/(2 pi 1e-3) = 159.155 Hz.
        r = p("resonance_frequency", inductance_h=0.01, capacitance_f=1e-4)
        self.assertAlmostEqual(r["result"], 159.1549, places=4)
        r = p("resonance_frequency", inductance_h=0.01, capacitance_f=1e-4,
              resistance_ohm=10)
        self.assertAlmostEqual(r["q_factor"], 1.0, places=12)
        self.assertAlmostEqual(r["bandwidth_hz"], 159.1549, places=4)
        # At resonance series impedance is just R, phase 0.
        r = p("ac_impedance", resistance_ohm=10, inductance_h=0.01,
              capacitance_f=1e-4, frequency_hz=159.15494309189535,
              voltage_rms_v=100)
        self.assertAlmostEqual(r["result"], 10.0, places=6)
        self.assertAlmostEqual(r["phase_deg"], 0.0, places=6)
        self.assertAlmostEqual(r["current_rms_a"], 10.0, places=6)
        self.assertAlmostEqual(r["average_power_w"], 1000.0, places=4)
        self.assertAlmostEqual(r["power_factor"], 1.0, places=9)

    def test_impedance_345(self):
        # R=3, XL=4 (f chosen so 2 pi f L = 4): |Z|=5, phase=53.13 deg.
        f = 4 / (2 * math.pi * 0.01)
        r = p("ac_impedance", resistance_ohm=3, inductance_h=0.01,
              frequency_hz=f, voltage_rms_v=100)
        self.assertAlmostEqual(r["result"], 5.0, places=9)
        self.assertAlmostEqual(r["phase_deg"], 53.130, places=3)
        self.assertAlmostEqual(r["current_rms_a"], 20.0, places=9)
        self.assertAlmostEqual(r["average_power_w"], 1200.0, places=6)
        self.assertAlmostEqual(r["reactive_power_var"], 1600.0, places=6)
        self.assertAlmostEqual(r["power_factor"], 0.6, places=12)
        # Pure resistance needs no frequency.
        r = p("ac_impedance", resistance_ohm=50)
        self.assertEqual(r["result"], 50.0)

    def test_rms_transformer_ac_power(self):
        r = p("rms_value", peak=120 * math.sqrt(2))
        self.assertAlmostEqual(r["result"], 120.0, places=9)
        r = p("rms_value", rms=120)
        self.assertAlmostEqual(r["result"], 169.706, places=3)
        r = p("rms_value", peak_to_peak=340)
        self.assertAlmostEqual(r["rms"], 120.208, places=3)
        r = p("transformer", primary_voltage_v=120, turns_primary=100,
              turns_secondary=10, primary_current_a=1)
        self.assertEqual(r["result"], 12.0)
        self.assertEqual(r["secondary_current_a"], 10.0)
        r = p("transformer", primary_voltage_v=120, turns_ratio=2)
        self.assertEqual(r["result"], 240.0)
        # 120 V, 10 A, phase 60: P=600 W, Q=1039 var, pf=0.5.
        r = p("ac_power", voltage_rms_v=120, current_rms_a=10, phase_deg=60)
        self.assertAlmostEqual(r["result"], 600.0, places=9)
        self.assertAlmostEqual(r["reactive_power_var"], 1039.23, places=2)
        self.assertAlmostEqual(r["power_factor"], 0.5, places=12)
        r = p("ac_power", voltage_rms_v=120, current_rms_a=10,
              power_factor=0.5)
        self.assertAlmostEqual(r["result"], 600.0, places=9)
        with self.assertRaises(StatsError):
            p("ac_power", voltage_rms_v=120, current_rms_a=10,
              power_factor=1.5)


class ValidationAndFormatting(unittest.TestCase):
    def test_unknown_op_param_and_missing(self):
        with self.assertRaises(StatsError):
            p("teleport", x=1)
        with self.assertRaises(StatsError):  # unknown parameter
            p("ohm", voltage_v=12, resistance_ohm=4, colour="red")
        with self.assertRaises(StatsError):  # missing parameter
            p("carnot_efficiency", t_hot_k=600)
        with self.assertRaises(StatsError):  # bool is not a number
            p("ohm", voltage_v=True, resistance_ohm=4)
        with self.assertRaises(StatsError):  # non-finite
            p("ohm", voltage_v=float("inf"), resistance_ohm=4)
        with self.assertRaises(StatsError):  # string number
            p("ohm", voltage_v="12", resistance_ohm=4)

    def test_digits_rounding_and_units_in_formatted(self):
        r = physics_em("carnot_efficiency", t_hot_k=600, t_cold_k=300,
                       digits=2)
        self.assertIn("0.50", r["formatted"])
        r = physics_em("ohm", voltage_v=10, resistance_ohm=3, digits=2)
        self.assertEqual(r["formatted"], "current = 3.33 A")
        r = physics_em("ohm", voltage_v=5, resistance_ohm=2, digits=0,
                       rounding="half_up")
        self.assertEqual(r["formatted"], "current = 3 A")
        with self.assertRaises(StatsError):
            physics_em("ohm", voltage_v=1, resistance_ohm=1, digits=99)
        with self.assertRaises(StatsError):
            physics_em("ohm", voltage_v=1, resistance_ohm=1,
                       rounding="bankers-ish")

    def test_ops_inventory_and_json(self):
        self.assertEqual(len(OPS), 60)
        self.assertEqual(len(set(OPS)), 60)
        for out in (p("ideal_gas", pressure_pa=101325, moles=1,
                      temperature_k=273.15),
                    p("snell", n1=1, n2=1.333, angle1_deg=45),
                    p("ac_impedance", resistance_ohm=3, inductance_h=0.01,
                      frequency_hz=60, voltage_rms_v=120),
                    p("rc_charge", capacitance_f=1e-3, voltage_v=10,
                      resistance_ohm=1000, time_s=1)):
            json.dumps(out)  # must not raise
            self.assertIn("formatted", out)
            self.assertIn("unit", out)


if __name__ == "__main__":
    unittest.main()
