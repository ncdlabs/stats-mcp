#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_physics -v"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from physics import StatsError, physics  # noqa: E402

G = 6.67430e-11
G_STD = 9.80665
EARTH_M, EARTH_R = 5.97219e24, 6.371e6


class Constants(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(physics("constants", name="c")["result"],
                         299792458.0)
        self.assertEqual(physics("constants", name="g_standard")["result"],
                         9.80665)
        self.assertAlmostEqual(physics("constants", name="G")["result"],
                               6.67430e-11)
        self.assertIn("m/s", physics("constants", name="c")["formatted"])

    def test_all_and_unknown(self):
        table = physics("constants")["result"]
        self.assertEqual(table["earth_mass"]["unit"], "kg")
        self.assertIn("G=", physics("constants")["formatted"])
        with self.assertRaises(StatsError):
            physics("constants", name="warp_factor")


class Kinematics(unittest.TestCase):
    def test_suvat_from_u_a_t(self):
        r = physics("suvat", u=0, a=2, t=3)
        self.assertEqual((r["s"], r["v"]), (9.0, 6.0))

    def test_suvat_every_triple(self):
        # Reference motion: u=3, a=2, t=4 -> v=11, s=28.
        ref = {"s": 28.0, "u": 3.0, "v": 11.0, "a": 2.0, "t": 4.0}
        keys = list(ref)
        for i in range(5):
            for j in range(i + 1, 5):
                given = {k: ref[k] for k in keys if k not in (keys[i],
                                                              keys[j])}
                r = physics("suvat", **given)
                for k in keys:
                    self.assertAlmostEqual(r[k], ref[k], places=9,
                                           msg=f"given={given} key={k}")

    def test_suvat_two_solutions(self):
        # Thrown up at 10 m/s, g=10: passes s=3.75 m at t=0.5 and t=1.5.
        r = physics("suvat", u=10, a=-10, s=3.75)
        self.assertEqual(len(r["solutions"]), 2)
        self.assertAlmostEqual(r["t"], 0.5)
        self.assertAlmostEqual(r["solutions"][1]["t"], 1.5)
        self.assertAlmostEqual(r["solutions"][1]["v"], -5.0)

    def test_suvat_consistency_checked(self):
        r = physics("suvat", u=0, a=2, t=3, v=6, s=9)
        self.assertEqual(r["s"], 9.0)
        with self.assertRaises(StatsError):
            physics("suvat", u=0, a=2, t=3, v=7)     # v != u+at
        with self.assertRaises(StatsError):
            physics("suvat", u=0, a=2)               # only 2 given
        with self.assertRaises(StatsError):
            physics("suvat", u=0, a=-2, s=10)        # unreachable
        with self.assertRaises(StatsError):
            physics("suvat", u=5, v=5, a=0)          # underdetermined
        with self.assertRaises(StatsError):
            physics("suvat", u=0, a=2, t=-1)         # negative time

    def test_projectile_45_degrees(self):
        r = physics("projectile", v0=20, angle_deg=45)
        self.assertAlmostEqual(r["range"], 400 / G_STD, places=9)
        self.assertAlmostEqual(r["range"], 40.7886, places=4)
        self.assertAlmostEqual(r["max_height"], 100 / G_STD, places=9)
        self.assertAlmostEqual(r["time_of_flight"],
                               2 * 20 * math.sin(math.radians(45)) / G_STD,
                               places=9)
        self.assertAlmostEqual(r["vx"], r["vy_initial"], places=12)
        self.assertAlmostEqual(r["vy_final"], -r["vy_initial"], places=9)
        self.assertAlmostEqual(r["speed_final"], 20.0, places=9)
        self.assertIn("m", r["formatted"])

    def test_projectile_from_height_horizontal(self):
        # Dropped-launched horizontally from 4.903325 m: falls in 1 s.
        r = physics("projectile", v0=10, angle_deg=0,
                    height0=G_STD / 2)
        self.assertAlmostEqual(r["time_of_flight"], 1.0, places=12)
        self.assertAlmostEqual(r["range"], 10.0, places=12)
        self.assertAlmostEqual(r["max_height"], G_STD / 2, places=12)
        with self.assertRaises(StatsError):
            physics("projectile", v0=10, angle_deg=120)
        with self.assertRaises(StatsError):
            physics("projectile", v0=-1, angle_deg=45)


class Dynamics(unittest.TestCase):
    def test_force_any_two(self):
        self.assertEqual(physics("force", mass=2, acceleration=3)
                         ["force"], 6.0)
        self.assertEqual(physics("force", force=6, mass=2)
                         ["acceleration"], 3.0)
        self.assertEqual(physics("force", force=6, acceleration=3)
                         ["mass"], 2.0)
        with self.assertRaises(StatsError):
            physics("force", mass=-2, acceleration=3)
        with self.assertRaises(StatsError):
            physics("force", force=6, mass=2, acceleration=3)

    def test_weight_friction_torque_spring(self):
        self.assertAlmostEqual(physics("weight", mass=10)["result"],
                               98.0665)
        self.assertAlmostEqual(
            physics("friction", mu=0.3, mass=10)["result"],
            0.3 * 10 * G_STD)
        self.assertAlmostEqual(
            physics("friction", mu=0.5, normal_force=40)["result"], 20.0)
        self.assertAlmostEqual(
            physics("torque", force=10, lever_arm=0.5)["result"], 5.0)
        self.assertAlmostEqual(
            physics("torque", force=10, lever_arm=0.5, angle_deg=30)
            ["result"], 2.5)
        self.assertEqual(
            physics("spring_force", spring_constant=100, displacement=0.2)
            ["result"], -20.0)

    def test_net_force(self):
        r = physics("net_force", forces=[10, -4, 1], mass=3.5)
        self.assertEqual(r["result"], 7.0)
        self.assertAlmostEqual(r["acceleration"], 2.0)

    def test_incline_frictionless_and_static(self):
        r = physics("incline", mass=10, angle_deg=30)
        self.assertAlmostEqual(r["acceleration"], G_STD / 2, places=12)
        self.assertAlmostEqual(r["normal_force"],
                               10 * G_STD * math.cos(math.radians(30)))
        self.assertTrue(r["slides"])
        # mu=0.3 on 30 deg: a = g(sin30 - 0.3 cos30)
        r = physics("incline", mass=10, angle_deg=30, mu=0.3)
        self.assertAlmostEqual(
            r["acceleration"],
            G_STD * (0.5 - 0.3 * math.cos(math.radians(30))))
        # mu >= tan(10 deg) ~ 0.176: block stays put.
        r = physics("incline", mass=10, angle_deg=10, mu=0.5)
        self.assertEqual(r["acceleration"], 0.0)
        self.assertFalse(r["slides"])

    def test_centripetal(self):
        r = physics("centripetal", mass=2, speed=3, radius=1.5)
        self.assertEqual(r["force"], 12.0)          # m v^2/r = 2*9/1.5
        self.assertEqual(r["acceleration"], 6.0)
        r = physics("centripetal", mass=2, angular_speed=2, radius=1.5)
        self.assertEqual(r["force"], 12.0)          # same motion, omega=v/r


class EnergyWorkPower(unittest.TestCase):
    def test_energies(self):
        self.assertEqual(physics("kinetic_energy", mass=2, speed=3)
                         ["result"], 9.0)
        self.assertAlmostEqual(
            physics("potential_energy", mass=2, height=5)["result"],
            2 * G_STD * 5)
        self.assertEqual(
            physics("elastic_potential_energy", spring_constant=100,
                    displacement=0.2)["result"], 2.0)
        r = physics("mechanical_energy", mass=2, speed=3, height=5)
        self.assertAlmostEqual(r["result"], 9 + 2 * G_STD * 5)

    def test_work_power_efficiency(self):
        self.assertAlmostEqual(
            physics("work", force=10, distance=5, angle_deg=60)["result"],
            25.0)
        self.assertEqual(physics("power", work=100, time=4)["result"], 25.0)
        self.assertEqual(physics("power", force=10, speed=3)["result"],
                         30.0)
        r = physics("efficiency", useful=80, total=100, digits=1)
        self.assertEqual(r["result"], 80.0)
        self.assertEqual(r["formatted"], "80.0%")
        with self.assertRaises(StatsError):
            physics("efficiency", useful=110, total=100)
        with self.assertRaises(StatsError):
            physics("power", work=100, time=0)

    def test_conservation_drop_and_rise(self):
        # Fall 5 m from rest: v = sqrt(2 g 5) ~ 9.903 m/s.
        r = physics("energy_conservation", height_initial=5,
                    height_final=0, mass=2)
        self.assertAlmostEqual(r["result"], math.sqrt(2 * G_STD * 5))
        self.assertAlmostEqual(r["kinetic_energy_final"],
                               2 * G_STD * 5)
        # Rise: v1=10 at h=0 reaches h=3 with sqrt(100 - 6g).
        r = physics("energy_conservation", height_initial=0,
                    height_final=3, speed_initial=10)
        self.assertAlmostEqual(r["result"],
                               math.sqrt(100 - 6 * G_STD))
        with self.assertRaises(StatsError):
            physics("energy_conservation", height_initial=0,
                    height_final=100, speed_initial=10)


class Momentum(unittest.TestCase):
    def test_momentum_impulse(self):
        self.assertEqual(physics("momentum", mass=2, velocity=-3)
                         ["result"], -6.0)
        self.assertEqual(physics("impulse", force=10, time=0.5)["result"],
                         5.0)
        self.assertEqual(
            physics("impulse", mass=2, v_initial=3, v_final=-1)["result"],
            -8.0)

    def test_elastic_equal_mass_swaps(self):
        r = physics("collision_elastic", m1=1, v1=5, m2=1, v2=0)
        self.assertAlmostEqual(r["v1_final"], 0.0, places=12)
        self.assertAlmostEqual(r["v2_final"], 5.0, places=12)
        self.assertAlmostEqual(r["kinetic_energy_loss"], 0.0, places=12)

    def test_elastic_unequal_conserves(self):
        r = physics("collision_elastic", m1=2, v1=3, m2=1, v2=-1)
        # Textbook: v1' = 1/3, v2' = 13/3.
        self.assertAlmostEqual(r["v1_final"], 1 / 3, places=12)
        self.assertAlmostEqual(r["v2_final"], 13 / 3, places=12)
        self.assertAlmostEqual(r["momentum_before"], 5.0)
        self.assertAlmostEqual(r["momentum_after"], 5.0, places=12)
        self.assertAlmostEqual(r["kinetic_energy_before"],
                               r["kinetic_energy_after"], places=12)

    def test_inelastic_sticks_and_loses_ke(self):
        r = physics("collision_inelastic", m1=2, v1=3, m2=1, v2=0)
        self.assertAlmostEqual(r["v1_final"], 2.0)
        self.assertAlmostEqual(r["v2_final"], 2.0)
        self.assertAlmostEqual(r["momentum_after"], 6.0)
        self.assertAlmostEqual(r["kinetic_energy_before"], 9.0)
        self.assertAlmostEqual(r["kinetic_energy_after"], 6.0)
        self.assertAlmostEqual(r["kinetic_energy_loss"], 3.0)

    def test_restitution_and_errors(self):
        r = physics("collision", m1=1, v1=4, m2=1, v2=0, restitution=0.5)
        self.assertAlmostEqual(r["v1_final"], 1.0)
        self.assertAlmostEqual(r["v2_final"], 3.0)
        with self.assertRaises(StatsError):
            physics("collision", m1=1, v1=4, m2=1, v2=0, restitution=1.5)
        with self.assertRaises(StatsError):
            physics("collision_elastic", m1=-1, v1=4, m2=1, v2=0)

    def test_center_of_mass(self):
        r = physics("center_of_mass", masses=[1, 3], positions=[0, 4])
        self.assertEqual(r["result"], 3.0)
        with self.assertRaises(StatsError):
            physics("center_of_mass", masses=[1], positions=[0, 1])


class Rotation(unittest.TestCase):
    def test_angular_kinematics(self):
        r = physics("angular_kinematics", omega0=0, alpha=2, t=3)
        self.assertEqual((r["theta"], r["omega"]), (9.0, 6.0))

    def test_moment_of_inertia_shapes(self):
        cases = [
            ({"shape": "point_mass", "mass": 2, "radius": 3}, 18.0),
            ({"shape": "hoop", "mass": 2, "radius": 3}, 18.0),
            ({"shape": "disk", "mass": 2, "radius": 3}, 9.0),
            ({"shape": "solid_sphere", "mass": 5, "radius": 1}, 2.0),
            ({"shape": "hollow_sphere", "mass": 3, "radius": 1}, 2.0),
            ({"shape": "rod_center", "mass": 12, "length": 1}, 1.0),
            ({"shape": "rod_end", "mass": 3, "length": 1}, 1.0),
            ({"shape": "hollow_cylinder", "mass": 2,
              "inner_radius": 1, "outer_radius": 3}, 10.0),
            ({"shape": "rectangular_plate", "mass": 12,
              "width": 3, "height": 4}, 25.0),
        ]
        for kw, expected in cases:
            self.assertAlmostEqual(
                physics("moment_of_inertia", **kw)["result"], expected,
                places=12, msg=str(kw))
        with self.assertRaises(StatsError):
            physics("moment_of_inertia", shape="torus", mass=1, radius=1)
        with self.assertRaises(StatsError):
            physics("moment_of_inertia", shape="disk", mass=1, radius=0)

    def test_rotational_energy_momentum(self):
        self.assertEqual(
            physics("rotational_kinetic_energy", inertia=2,
                    angular_speed=3)["result"], 9.0)
        self.assertEqual(
            physics("angular_momentum", inertia=2, angular_speed=3)
            ["result"], 6.0)
        self.assertEqual(
            physics("angular_momentum", mass=2, speed=3, radius=0.5)
            ["result"], 3.0)
        self.assertEqual(
            physics("angular_acceleration", torque=10, inertia=2)
            ["result"], 5.0)
        self.assertEqual(
            physics("tangential_velocity", angular_speed=2, radius=3)
            ["result"], 6.0)

    def test_rolling_energy_split_and_drop(self):
        # Solid sphere m=5, r=0.5, v=2: KE = 1/2 m v^2 (1+2/5) = 14 J.
        r = physics("rolling", mass=5, radius=0.5, shape="solid_sphere",
                    speed=2)
        self.assertAlmostEqual(r["kinetic_energy"], 14.0)
        self.assertAlmostEqual(r["rotational_kinetic_energy"], 4.0)
        self.assertAlmostEqual(r["angular_speed"], 4.0)
        # Hoop rolling down h: v = sqrt(g h) (beta=1).
        r = physics("rolling", mass=1, radius=0.5, shape="hoop",
                    height=10)
        self.assertAlmostEqual(r["speed"], math.sqrt(G_STD * 10))
        # Disk is faster than hoop from the same height.
        disk = physics("rolling", mass=1, radius=0.5, shape="disk",
                       height=10)["speed"]
        self.assertGreater(disk, r["speed"])
        self.assertAlmostEqual(disk, math.sqrt(2 * G_STD * 10 / 1.5))


class Gravitation(unittest.TestCase):
    def test_newton_force_earth_moon(self):
        r = physics("gravitational_force", m1=EARTH_M,
                    m2=7.34767309e22, distance=3.844e8)
        self.assertAlmostEqual(r["result"] / 1.982e20, 1.0, places=3)

    def test_orbital_velocity_earth_surface(self):
        r = physics("orbital_velocity", central_mass=EARTH_M,
                    radius=EARTH_R)
        self.assertAlmostEqual(r["result"],
                               math.sqrt(G * EARTH_M / EARTH_R), places=6)
        self.assertAlmostEqual(r["result"], 7909, delta=5)  # ~7.9 km/s

    def test_orbital_period_iss_altitude(self):
        # ISS: ~408 km up, period ~92.9 min.
        r = physics("orbital_period", central_mass=EARTH_M,
                    altitude=408e3, body_radius=EARTH_R)
        self.assertAlmostEqual(r["period"] / 60, 92.9, delta=1.0)
        self.assertAlmostEqual(r["orbital_velocity"], 7660, delta=30)

    def test_escape_and_surface_gravity(self):
        v_esc = physics("escape_velocity", central_mass=EARTH_M,
                        radius=EARTH_R)["result"]
        self.assertAlmostEqual(v_esc, 11186, delta=10)      # ~11.2 km/s
        v_orb = physics("orbital_velocity", central_mass=EARTH_M,
                        radius=EARTH_R)["result"]
        self.assertAlmostEqual(v_esc / v_orb, math.sqrt(2), places=12)
        g = physics("surface_gravity", central_mass=EARTH_M,
                    radius=EARTH_R)["result"]
        self.assertAlmostEqual(g, 9.82, delta=0.05)

    def test_gravity_at_altitude(self):
        # At one Earth radius up, g quarters.
        r = physics("gravity_at_altitude", altitude=EARTH_R,
                    surface_gravity=G_STD, body_radius=EARTH_R)
        self.assertAlmostEqual(r["result"], G_STD / 4, places=12)
        r2 = physics("gravity_at_altitude", altitude=EARTH_R,
                     central_mass=EARTH_M, body_radius=EARTH_R)
        g_surface = physics("surface_gravity", central_mass=EARTH_M,
                            radius=EARTH_R)["result"]
        self.assertAlmostEqual(r2["result"], g_surface / 4, places=9)

    def test_gravitational_potential_energy(self):
        r = physics("gravitational_potential_energy", m1=EARTH_M, m2=1,
                    distance=EARTH_R)
        self.assertLess(r["result"], 0)
        self.assertAlmostEqual(-r["result"], G * EARTH_M / EARTH_R,
                               places=3)


class Fluids(unittest.TestCase):
    def test_pressure_density(self):
        self.assertEqual(physics("pressure", force=100, area=2)["result"],
                         50.0)
        self.assertEqual(physics("density", mass=10, volume=2)["result"],
                         5.0)
        with self.assertRaises(StatsError):
            physics("pressure", force=100, area=0)

    def test_hydrostatic_and_buoyancy(self):
        r = physics("hydrostatic_pressure", density=1000, depth=10,
                    surface_pressure=101325)
        self.assertAlmostEqual(r["gauge_pressure"], 1000 * G_STD * 10)
        self.assertAlmostEqual(r["pressure"], 101325 + 98066.5)
        self.assertAlmostEqual(
            physics("buoyancy", density=1000, volume=0.5)["result"],
            1000 * 0.5 * G_STD)

    def test_continuity(self):
        r = physics("continuity", area1=0.02, velocity1=1, area2=0.01)
        self.assertAlmostEqual(r["velocity2"], 2.0)
        self.assertAlmostEqual(r["flow_rate"], 0.02)
        # Halving the diameter quadruples the speed.
        r = physics("continuity", diameter1=0.2, velocity1=1,
                    diameter2=0.1)
        self.assertAlmostEqual(r["velocity2"], 4.0)
        self.assertEqual(physics("flow_rate", area=0.02, speed=3)
                         ["result"], 0.06)

    def test_bernoulli_pressure_and_velocity(self):
        # Water speeds 1 -> 2 m/s at same height: dp = -1/2 rho (4-1).
        r = physics("bernoulli", density=1000, pressure1=101325,
                    velocity1=1, velocity2=2)
        self.assertAlmostEqual(r["pressure2"], 101325 - 1500)
        r = physics("bernoulli", density=1000, pressure1=101325,
                    velocity1=1, pressure2=101325 - 1500)
        self.assertAlmostEqual(r["velocity2"], 2.0, places=12)
        self.assertEqual(r["result"], r["velocity2"])
        # Height term: static fluid, 10 m up loses rho g h of pressure.
        r = physics("bernoulli", density=1000, pressure1=200000,
                    velocity1=0, velocity2=0, height1=0, height2=10)
        self.assertAlmostEqual(r["pressure2"], 200000 - 1000 * G_STD * 10)
        with self.assertRaises(StatsError):
            physics("bernoulli", density=1000, pressure1=1000,
                    velocity1=0, pressure2=10 ** 9)   # impossible
        with self.assertRaises(StatsError):
            physics("bernoulli", density=1000, pressure1=1000,
                    velocity1=0)                      # nothing to solve

    def test_poiseuille_reynolds_torricelli(self):
        r = physics("poiseuille", radius=0.01, length=1,
                    viscosity=0.001, pressure_drop=1000)
        self.assertAlmostEqual(r["result"], math.pi * 0.00125, places=12)
        r = physics("reynolds", density=1000, speed=1, diameter=0.1,
                    viscosity=0.001)
        self.assertAlmostEqual(r["result"], 100000.0)
        self.assertEqual(r["regime"], "turbulent")
        r = physics("reynolds", density=1000, speed=0.01, diameter=0.1,
                    viscosity=0.001)
        self.assertEqual(r["regime"], "laminar")
        self.assertAlmostEqual(
            physics("torricelli", height=5)["result"],
            math.sqrt(2 * G_STD * 5))


class SHM(unittest.TestCase):
    def test_pendulum_one_metre(self):
        r = physics("pendulum", length=1)
        self.assertAlmostEqual(r["period"],
                               2 * math.pi / math.sqrt(G_STD), places=12)
        self.assertAlmostEqual(r["period"], 2.0064, places=4)
        self.assertAlmostEqual(r["frequency"], 1 / r["period"], places=12)
        # Quadrupling length doubles period.
        self.assertAlmostEqual(physics("pendulum", length=4)["period"],
                               2 * r["period"], places=12)

    def test_spring_shm(self):
        # m=1, k=100 -> omega=10, T=2pi/10.
        r = physics("spring_shm", mass=1, spring_constant=100,
                    amplitude=0.1)
        self.assertAlmostEqual(r["angular_frequency"], 10.0)
        self.assertAlmostEqual(r["period"], 2 * math.pi / 10, places=12)
        self.assertAlmostEqual(r["max_speed"], 1.0)
        self.assertAlmostEqual(r["total_energy"], 0.5)

    def test_shm_energy_both_forms(self):
        a = physics("shm_energy", spring_constant=100, amplitude=0.1)
        b = physics("shm_energy", mass=1, angular_frequency=10,
                    amplitude=0.1)
        self.assertAlmostEqual(a["result"], 0.5)
        self.assertAlmostEqual(a["result"], b["result"], places=12)

    def test_frequency_period(self):
        r = physics("frequency_period", frequency=2)
        self.assertEqual(r["period"], 0.5)
        self.assertAlmostEqual(r["angular_frequency"], 4 * math.pi)
        r = physics("frequency_period", period=0.5)
        self.assertEqual(r["frequency"], 2.0)
        with self.assertRaises(StatsError):
            physics("frequency_period", frequency=2, period=0.5)


class Conventions(unittest.TestCase):
    def test_digits_rounding_unit_in_formatted(self):
        r = physics("kinetic_energy", mass=2, speed=3, digits=2)
        self.assertEqual(r["formatted"], "9.00 J")
        r = physics("weight", mass=1, digits=2, rounding="half_up")
        self.assertEqual(r["formatted"], "9.81 N")
        with self.assertRaises(StatsError):
            physics("weight", mass=1, digits=99)
        with self.assertRaises(StatsError):
            physics("weight", mass=1, rounding="bankers-ish")
        with self.assertRaises(StatsError):
            physics("weight", mass=1, digits=True)

    def test_fail_loud(self):
        for op, kw in [
                ("teleport", {}),
                ("kinetic_energy", {"mass": -1, "speed": 3}),
                ("kinetic_energy", {"mass": 1}),               # missing
                ("kinetic_energy", {"mass": 1, "speed": 3,
                                    "color": "red"}),          # unknown kw
                ("kinetic_energy", {"mass": "one", "speed": 3}),
                ("pendulum", {"length": 0}),
                ("orbital_velocity", {"central_mass": EARTH_M,
                                      "radius": -1}),
                ("friction", {"mu": -0.1, "mass": 1}),
                ("incline", {"mass": 1, "angle_deg": 90}),
        ]:
            with self.assertRaises(StatsError, msg=f"{op} {kw}"):
                physics(op, **kw)

    def test_json_serialisable_with_formatted(self):
        outs = [
            physics("constants"), physics("constants", name="G"),
            physics("suvat", u=0, a=2, t=3),
            physics("projectile", v0=20, angle_deg=45),
            physics("collision_elastic", m1=1, v1=5, m2=1, v2=0),
            physics("bernoulli", density=1000, pressure1=101325,
                    velocity1=1, velocity2=2),
            physics("pendulum", length=1),
            physics("reynolds", density=1000, speed=1, diameter=0.1,
                    viscosity=0.001),
            physics("rolling", mass=1, radius=0.5, shape="disk",
                    height=10),
            physics("orbital_period", central_mass=EARTH_M,
                    radius=EARTH_R),
        ]
        for out in outs:
            json.dumps(out)  # must not raise
            self.assertIn("formatted", out)
            self.assertIn("unit", out)


if __name__ == "__main__":
    unittest.main()
