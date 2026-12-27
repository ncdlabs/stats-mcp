import math
import unittest

from core import StatsError
from quantum_astro import AU, C, M_EARTH, M_SUN, R_EARTH, quantum_astro as qa


class QuantumAstro(unittest.TestCase):
    def test_photon_500nm(self):
        r = qa("photon", wavelength_m=500e-9)
        self.assertAlmostEqual(r["energy_ev"], 2.4797, places=3)

    def test_bohr_ground_and_lyman(self):
        self.assertAlmostEqual(qa("bohr", n=1)["energy_ev"], -13.6057, places=3)
        r = qa("bohr", n=2, n_final=1)
        self.assertAlmostEqual(r["photon_wavelength_m"], 121.57e-9, delta=0.5e-9)

    def test_photoelectric_no_emission(self):
        r = qa("photoelectric", wavelength_m=600e-9, work_function_ev=4.0)
        self.assertFalse(r["emits"]); self.assertEqual(r["max_kinetic_energy_ev"], 0.0)

    def test_compton_180(self):
        r = qa("compton", angle_deg=180)
        self.assertAlmostEqual(r["wavelength_shift_m"], 4.8526e-12, delta=1e-15)

    def test_gamma_08c(self):
        r = qa("relativity", beta=0.8, proper_time_s=10, proper_length_m=10)
        self.assertAlmostEqual(r["gamma"], 5 / 3, places=9)
        self.assertAlmostEqual(r["dilated_time_s"], 50 / 3, places=9)
        self.assertAlmostEqual(r["contracted_length_m"], 6.0, places=9)

    def test_velocity_addition_never_c(self):
        r = qa("velocity_addition", u_m_s=0.9 * C, v_m_s=0.9 * C)
        self.assertLess(r["result_m_s"], C)
        self.assertAlmostEqual(r["beta"], 1.8 / 1.81, places=9)

    def test_kepler_earth(self):
        r = qa("kepler", semi_major_axis_m=AU)
        self.assertAlmostEqual(r["period_years"], 1.0, delta=0.01)

    def test_escape_earth(self):
        r = qa("orbit", central_mass_kg=M_EARTH, radius_m=R_EARTH)
        self.assertAlmostEqual(r["escape_velocity_m_s"], 11186, delta=30)
        self.assertAlmostEqual(r["surface_gravity_m_s2"], 9.82, delta=0.05)

    def test_distance_modulus_10pc(self):
        r = qa("magnitude", absolute_magnitude=5.0, distance_pc=10)
        self.assertAlmostEqual(r["apparent_magnitude"], 5.0, places=9)
        r2 = qa("magnitude", apparent_magnitude=10.0, absolute_magnitude=5.0)
        self.assertAlmostEqual(r2["distance_pc"], 100.0, places=6)

    def test_schwarzschild_sun(self):
        self.assertAlmostEqual(qa("schwarzschild", mass_kg=M_SUN)["schwarzschild_radius_m"],
                               2953, delta=5)

    def test_parallax_and_synodic(self):
        self.assertAlmostEqual(qa("parallax", parallax_arcsec=0.1)["distance_pc"], 10.0)
        # Earth/Mars synodic ~780 days
        r = qa("synodic", period1_s=365.25 * 86400, period2_s=687 * 86400)
        self.assertAlmostEqual(r["synodic_period_days"], 780, delta=2)

    def test_blackbody_sun_peak(self):
        r = qa("blackbody", temperature_k=5778)
        self.assertAlmostEqual(r["peak_wavelength_m"], 501.5e-9, delta=2e-9)

    def test_stellar_sun(self):
        r = qa("stellar", radius_m=6.957e8, temperature_k=5772)
        self.assertAlmostEqual(r["luminosity_solar"], 1.0, delta=0.02)

    def test_fail_loud(self):
        with self.assertRaises(StatsError):
            qa("photon", wavelength_m=-1)
        with self.assertRaises(StatsError):
            qa("relativity", beta=1.0)
        with self.assertRaises(StatsError):
            qa("nope")


if __name__ == "__main__":
    unittest.main()
