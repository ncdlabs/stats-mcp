#!/usr/bin/env python3
"""Classical mechanics (SI units in and out). Stdlib only.

Conventions follow core.py/units.py: StatsError on any bad or
physically impossible input (fail loud, never guess), JSON-serialisable
dicts with `result`, `unit`, and a `formatted` string naming the unit,
rounding once at formatting via `digits`/`rounding`.

Entry point: physics(op, digits=None, rounding="half_even", **kw)

Ops (all quantities SI; angles in degrees as `angle_deg` unless noted;
`g` defaults to standard gravity 9.80665 m/s^2 where it appears):

  constants            [name] -> one constant, or all if name omitted
  suvat                any 3+ of s,u,v,a,t -> all five (see below)
  projectile           v0, angle_deg [, g, height0]
  force                any 2 of force,mass,acceleration -> the third
  weight               mass [, g]
  net_force            forces (list) [, mass -> acceleration]
  friction             mu, and normal_force or mass [, g]
  incline              mass, angle_deg [, mu, g]
  centripetal          mass, radius, and speed or angular_speed
  torque               force, lever_arm [, angle_deg=90]
  spring_force         spring_constant (k), displacement (x)
  kinetic_energy       mass, speed (v)
  potential_energy     mass, height [, g]   (gravitational)
  elastic_potential_energy  spring_constant, displacement
  mechanical_energy    mass, speed, height [, g]
  work                 force, distance [, angle_deg=0]
  power                work+time, or force+speed
  efficiency           useful, total -> percent
  energy_conservation  height_initial, height_final [, speed_initial, g,
                       mass] -> speed_final from mgh + 1/2 mv^2 const
  momentum             mass, velocity
  impulse              force+time, or mass + (delta_v | v_initial,v_final)
  collision            m1,v1,m2,v2 [, restitution=1]
  collision_elastic    m1,v1,m2,v2
  collision_inelastic  m1,v1,m2,v2   (perfectly inelastic: they stick)
  center_of_mass       masses, positions (equal-length lists)
  angular_kinematics   any 3+ of theta,omega0,omega,alpha,t
  moment_of_inertia    shape, mass, and radius/length/width/height
                       shapes: point_mass, hoop, disk, solid_cylinder,
                       hollow_cylinder (inner_radius, outer_radius),
                       solid_sphere, hollow_sphere, rod_center, rod_end,
                       rectangular_plate (width, height)
  rotational_kinetic_energy  inertia, angular_speed (omega)
  angular_momentum     inertia+angular_speed, or mass+speed+radius
  angular_acceleration torque, inertia
  tangential_velocity  angular_speed, radius
  rolling              mass, radius, shape|beta, and speed or height
                       [, g] -> KE split / speed after dropping `height`
  gravitational_force  m1, m2, distance
  gravitational_potential_energy  m1, m2, distance  (-G m1 m2 / r)
  orbital_velocity     central_mass, radius (or altitude+body_radius)
  orbital_period       central_mass, radius (or altitude+body_radius)
  escape_velocity      central_mass, radius (or altitude+body_radius)
  surface_gravity      central_mass, radius
  gravity_at_altitude  altitude + (central_mass+body_radius |
                       surface_gravity+body_radius)
  pressure             force, area
  density              mass, volume
  hydrostatic_pressure density, depth [, g, surface_pressure=0]
  buoyancy             density, volume [, g]  (volume = submerged)
  flow_rate            area, speed
  continuity           (area1|diameter1), velocity1, (area2|diameter2)
  bernoulli            density, pressure1, velocity1, and exactly one of
                       pressure2/velocity2 [, height1, height2, g]
  poiseuille           radius, length, viscosity, pressure_drop
  reynolds             density, speed, length|diameter, viscosity
  torricelli           height [, g]
  pendulum             length [, g, mass]
  spring_shm           mass, spring_constant [, amplitude]
  shm_energy           spring_constant+amplitude, or
                       mass+angular_frequency+amplitude
  frequency_period     frequency xor period -> the other + omega

suvat/angular_kinematics: give at least 3 of the 5; extra values are
checked for consistency. When the given three admit two physical
solutions (e.g. u,a,s with the body passing s twice), `result` holds
the earliest-time solution and `solutions` lists all of them.
"""
import math

from core import ROUNDING, StatsError, _out, fmt, num

G_CONST = 6.67430e-11          # m^3/(kg s^2), CODATA 2018
G_STD = 9.80665                # m/s^2, exact by definition

_CONSTANTS = {
    # name: (value, unit)
    "G": (G_CONST, "m^3/(kg*s^2)"),
    "gravitational_constant": (G_CONST, "m^3/(kg*s^2)"),
    "g_standard": (G_STD, "m/s^2"),
    "standard_gravity": (G_STD, "m/s^2"),
    "c": (299792458.0, "m/s"),
    "speed_of_light": (299792458.0, "m/s"),
    "h": (6.62607015e-34, "J*s"),
    "planck_constant": (6.62607015e-34, "J*s"),
    "hbar": (1.054571817e-34, "J*s"),
    "e": (1.602176634e-19, "C"),
    "elementary_charge": (1.602176634e-19, "C"),
    "k_B": (1.380649e-23, "J/K"),
    "boltzmann_constant": (1.380649e-23, "J/K"),
    "avogadro": (6.02214076e23, "1/mol"),
    "gas_constant": (8.314462618, "J/(mol*K)"),
    "epsilon_0": (8.8541878128e-12, "F/m"),
    "mu_0": (1.25663706212e-6, "H/m"),
    "stefan_boltzmann": (5.670374419e-8, "W/(m^2*K^4)"),
    "standard_atmosphere": (101325.0, "Pa"),
    "earth_mass": (5.97219e24, "kg"),
    "earth_radius": (6.371e6, "m"),
    "moon_mass": (7.34767309e22, "kg"),
    "sun_mass": (1.98847e30, "kg"),
    "astronomical_unit": (1.495978707e11, "m"),
    "electron_mass": (9.1093837015e-31, "kg"),
    "proton_mass": (1.67262192369e-27, "kg"),
    "neutron_mass": (1.67492749804e-27, "kg"),
}


# ------------------------------------------------------------------ helpers
def _only(kw, allowed):
    bad = sorted(set(kw) - set(allowed))
    if bad:
        raise StatsError(f"unknown parameter(s): {', '.join(bad)}")


def _get(kw, *names, default=None, required=False):
    """First present alias wins; two different aliases present = error."""
    present = [n for n in names if kw.get(n) is not None]
    if len(present) > 1:
        raise StatsError(f"give only one of {', '.join(names)}")
    if not present:
        if required:
            raise StatsError(f"missing required parameter: {names[0]}")
        return default
    return num(kw[present[0]], present[0])


def _pos(v, name):
    if v <= 0:
        raise StatsError(f"{name} must be > 0")
    return v


def _nonneg(v, name):
    if v < 0:
        raise StatsError(f"{name} must be >= 0")
    return v


def _mass(kw, *names):
    return _pos(_get(kw, *(names or ("mass",)), required=True), names[0]
                if names else "mass")


def _g(kw):
    return _pos(_get(kw, "g", default=G_STD), "g")


def _angle_rad(kw, default=None):
    deg, rad = kw.get("angle_deg"), kw.get("angle_rad")
    if deg is not None and rad is not None:
        raise StatsError("give only one of angle_deg, angle_rad")
    if deg is not None:
        return math.radians(num(deg, "angle_deg"))
    if rad is not None:
        return num(rad, "angle_rad")
    if default is None:
        raise StatsError("missing required parameter: angle_deg")
    return math.radians(default)


def _finish(op, result, unit, digits, rounding, extra=None, formatted=None):
    if isinstance(result, (int, float)) and not math.isfinite(result):
        raise StatsError("result is not finite")
    out = {"result": result, "unit": unit, "op": op}
    if extra:
        out.update(extra)
    if formatted is None:
        formatted = f"{fmt(result, digits, rounding)} {unit}".strip()
    return _out(out, formatted)


def _multi(op, fields, digits, rounding, primary=None):
    """fields: {name: (value, unit)}; result = primary value or dict."""
    extra = {k: v for k, (v, _u) in fields.items()}
    formatted = ", ".join(
        f"{k}={fmt(v, digits, rounding)} {u}".strip()
        for k, (v, u) in fields.items())
    if primary is not None:
        value, unit = fields[primary]
        return _finish(op, value, unit, digits, rounding, extra, formatted)
    return _finish(op, dict(extra), "", digits, rounding, extra, formatted)


# ------------------------------------------------------------------ suvat
def _suvat_solve(given):
    """given: subset of s,u,v,a,t (>=3). Returns (full dict, solutions)."""
    keys = ("s", "u", "v", "a", "t")
    if len(given) < 3:
        raise StatsError("suvat needs at least 3 of s,u,v,a,t")
    if "t" in given and given["t"] < 0:
        raise StatsError("t must be >= 0")
    if len(given) >= 4:
        full = dict(given)
        if len(full) == 4:  # derive the missing one, then verify all
            missing = next(k for k in keys if k not in full)
            s, u, v, a, t = (full.get(k) for k in keys)
            if missing == "s":
                full["s"] = u * t + 0.5 * a * t * t
            elif missing == "u":
                full["u"] = v - a * t
            elif missing == "v":
                full["v"] = u + a * t
            elif missing == "a":
                if t == 0:
                    raise StatsError("a undetermined when t=0")
                full["a"] = (v - u) / t
            else:  # t
                if a != 0:
                    full["t"] = (v - u) / a
                elif u != 0:
                    full["t"] = s / u
                else:
                    raise StatsError("t undetermined (a=0, u=0)")
        s, u, v, a, t = (full[k] for k in keys)
        for lhs, rhs, eq in ((v, u + a * t, "v=u+at"),
                             (s, u * t + 0.5 * a * t * t, "s=ut+at^2/2"),
                             (s, (u + v) * t / 2, "s=(u+v)t/2")):
            if abs(lhs - rhs) > 1e-6 * max(1.0, abs(lhs), abs(rhs)):
                raise StatsError(f"inconsistent suvat values: {eq} violated")
        if t < -1e-12:
            raise StatsError("no solution with t >= 0")
        full["t"] = max(t, 0.0)
        return full, [full]

    missing = tuple(k for k in keys if k not in given)
    s, u, v, a, t = (given.get(k) for k in keys)
    sols = []

    def add(s_, u_, v_, a_, t_):
        if t_ is not None and t_ >= -1e-12:
            sols.append({"s": s_, "u": u_, "v": v_, "a": a_,
                         "t": max(t_, 0.0)})

    if missing == ("s", "t"):            # u, v, a
        if a == 0:
            raise StatsError("inconsistent (a=0, u!=v)" if u != v else
                             "underdetermined (a=0, u=v): t,s not fixed")
        add((u + v) * (v - u) / a / 2, u, v, a, (v - u) / a)
    elif missing == ("s", "a"):          # u, v, t
        if t == 0:
            raise StatsError("inconsistent (t=0, u!=v)" if u != v else
                             "underdetermined (t=0): a not fixed")
        add((u + v) * t / 2, u, v, (v - u) / t, t)
    elif missing == ("s", "u"):          # v, a, t
        add(v * t - 0.5 * a * t * t, v - a * t, v, a, t)
    elif missing == ("s", "v"):          # u, a, t
        add(u * t + 0.5 * a * t * t, u, u + a * t, a, t)
    elif missing == ("a", "t"):          # u, v, s
        if u + v == 0:
            raise StatsError("inconsistent (u=-v, s!=0)" if s != 0 else
                             "underdetermined (u=-v, s=0): a,t not fixed")
        t_ = 2 * s / (u + v)
        if t_ == 0:
            raise StatsError("underdetermined (s=0, u=v): a not fixed")
        add(s, u, v, (v - u) / t_, t_)
    elif missing == ("u", "t"):          # v, a, s
        disc = v * v - 2 * a * s
        if disc < 0:
            raise StatsError("no real solution: v^2 < 2as")
        for u_ in {math.sqrt(disc), -math.sqrt(disc)}:
            if a != 0:
                add(s, u_, v, a, (v - u_) / a)
            elif u_ == v and u_ != 0:
                add(s, u_, v, a, s / u_)
            elif u_ == v == 0 and s == 0:
                raise StatsError("underdetermined (u=v=a=s=0): t not fixed")
    elif missing == ("v", "t"):          # u, a, s
        disc = u * u + 2 * a * s
        if disc < 0:
            raise StatsError("no real solution: u^2 + 2as < 0")
        for v_ in {math.sqrt(disc), -math.sqrt(disc)}:
            if a != 0:
                add(s, u, v_, a, (v_ - u) / a)
            elif v_ == u and u != 0:
                add(s, u, v_, a, s / u)
            elif v_ == u == 0 and s == 0:
                raise StatsError("underdetermined (u=v=a=s=0): t not fixed")
    elif missing == ("u", "a"):          # v, t, s
        if t == 0:
            raise StatsError("inconsistent (t=0, s!=0)" if s != 0 else
                             "underdetermined (t=0): u,a not fixed")
        u_ = 2 * s / t - v
        add(s, u_, v, (v - u_) / t, t)
    elif missing == ("v", "a"):          # u, t, s
        if t == 0:
            raise StatsError("inconsistent (t=0, s!=0)" if s != 0 else
                             "underdetermined (t=0): v,a not fixed")
        v_ = 2 * s / t - u
        add(s, u, v_, (v_ - u) / t, t)
    elif missing == ("u", "v"):          # a, t, s
        if t == 0:
            raise StatsError("inconsistent (t=0, s!=0)" if s != 0 else
                             "underdetermined (t=0): u,v not fixed")
        u_ = (s - 0.5 * a * t * t) / t
        add(s, u_, u_ + a * t, a, t)
    if not sols:
        raise StatsError("no solution with t >= 0")
    sols.sort(key=lambda d: d["t"])
    # De-duplicate identical solutions (discriminant zero).
    uniq = [sols[0]] + [d for d in sols[1:]
                        if any(abs(d[k] - sols[0][k]) > 1e-12 for k in keys)]
    return uniq[0], uniq


# ------------------------------------------------------------------ ops
def _op_constants(kw, digits, rounding):
    _only(kw, ("name",))
    name = kw.get("name")
    if name is None:
        table = {k: {"value": v, "unit": u}
                 for k, (v, u) in sorted(_CONSTANTS.items())}
        return _finish("constants", table, "", digits, rounding,
                       formatted="; ".join(
                           f"{k}={fmt(v, digits, rounding)} {u}"
                           for k, (v, u) in sorted(_CONSTANTS.items())))
    if not isinstance(name, str) or name not in _CONSTANTS:
        raise StatsError(f"unknown constant {name!r}; one of "
                         f"{sorted(_CONSTANTS)}")
    value, unit = _CONSTANTS[name]
    return _finish("constants", value, unit, digits, rounding,
                   {"name": name},
                   f"{name} = {fmt(value, digits, rounding)} {unit}")


def _op_suvat(kw, digits, rounding):
    _only(kw, ("s", "u", "v", "a", "t"))
    given = {k: num(kw[k], k) for k in kw if kw[k] is not None}
    full, sols = _suvat_solve(given)
    units = {"s": "m", "u": "m/s", "v": "m/s", "a": "m/s^2", "t": "s"}
    out = _multi("suvat", {k: (full[k], units[k]) for k in
                           ("s", "u", "v", "a", "t")}, digits, rounding)
    if len(sols) > 1:
        out["solutions"] = sols
        out["formatted"] += f" ({len(sols)} solutions; earliest shown)"
    return out


def _op_projectile(kw, digits, rounding):
    _only(kw, ("v0", "speed", "angle_deg", "angle_rad", "g",
               "height0", "y0"))
    v0 = _nonneg(_get(kw, "v0", "speed", required=True), "v0")
    theta = _angle_rad(kw)
    if not -math.pi / 2 <= theta <= math.pi / 2:
        raise StatsError("angle_deg must be in [-90, 90]")
    g = _g(kw)
    y0 = _nonneg(_get(kw, "height0", "y0", default=0.0), "height0")
    vx, vy = v0 * math.cos(theta), v0 * math.sin(theta)
    disc = vy * vy + 2 * g * y0
    t_flight = (vy + math.sqrt(disc)) / g
    if t_flight <= 0:
        raise StatsError("projectile never airborne (check v0/angle/height0)")
    vy_final = vy - g * t_flight
    fields = {
        "range": (vx * t_flight, "m"),
        "max_height": (y0 + vy * vy / (2 * g) if vy > 0 else y0, "m"),
        "time_of_flight": (t_flight, "s"),
        "vx": (vx, "m/s"), "vy_initial": (vy, "m/s"),
        "vy_final": (vy_final, "m/s"),
        "speed_final": (math.hypot(vx, vy_final), "m/s"),
    }
    return _multi("projectile", fields, digits, rounding, primary="range")


def _op_force(kw, digits, rounding):
    _only(kw, ("force", "mass", "acceleration", "a"))
    f = _get(kw, "force")
    m = _get(kw, "mass")
    a = _get(kw, "acceleration", "a")
    given = [x is not None for x in (f, m, a)]
    if sum(given) != 2:
        raise StatsError("force needs exactly 2 of force,mass,acceleration")
    if m is not None:
        _pos(m, "mass")
    if f is None:
        f = m * a
    elif m is None:
        if a == 0:
            raise StatsError("mass undetermined when acceleration=0")
        m = f / a
        _pos(m, "mass (force/acceleration)")
    else:
        a = f / m
    return _multi("force", {"force": (f, "N"), "mass": (m, "kg"),
                            "acceleration": (a, "m/s^2")},
                  digits, rounding, primary="force")


def _op_weight(kw, digits, rounding):
    _only(kw, ("mass", "g"))
    m, g = _mass(kw), _g(kw)
    return _finish("weight", m * g, "N", digits, rounding,
                   {"mass": m, "g": g})


def _op_net_force(kw, digits, rounding):
    _only(kw, ("forces", "mass"))
    forces = kw.get("forces")
    if not isinstance(forces, list) or not forces or len(forces) > 10000:
        raise StatsError("forces must be a non-empty list of numbers")
    total = sum(num(f, f"forces[{i}]") for i, f in enumerate(forces))
    extra = {"forces": [float(f) for f in forces]}
    if kw.get("mass") is not None:
        m = _mass(kw)
        extra.update(mass=m, acceleration=total / m)
    return _finish("net_force", total, "N", digits, rounding, extra)


def _op_friction(kw, digits, rounding):
    _only(kw, ("mu", "normal_force", "mass", "g"))
    mu = _nonneg(_get(kw, "mu", required=True), "mu")
    if kw.get("normal_force") is not None and kw.get("mass") is not None:
        raise StatsError("give only one of normal_force, mass")
    if kw.get("normal_force") is not None:
        normal = _nonneg(_get(kw, "normal_force"), "normal_force")
    elif kw.get("mass") is not None:
        normal = _mass(kw) * _g(kw)
    else:
        raise StatsError("friction needs normal_force or mass")
    return _finish("friction", mu * normal, "N", digits, rounding,
                   {"mu": mu, "normal_force": normal})


def _op_incline(kw, digits, rounding):
    _only(kw, ("mass", "angle_deg", "angle_rad", "mu", "g"))
    m, g = _mass(kw), _g(kw)
    theta = _angle_rad(kw)
    if not 0 <= theta < math.pi / 2:
        raise StatsError("incline angle_deg must be in [0, 90)")
    mu = _nonneg(_get(kw, "mu", default=0.0), "mu")
    weight = m * g
    parallel = weight * math.sin(theta)
    normal = weight * math.cos(theta)
    friction = mu * normal
    # From rest: static friction holds the block if mu >= tan(theta).
    slides = parallel > friction
    accel = (parallel - friction) / m if slides else 0.0
    fields = {"acceleration": (accel, "m/s^2"),
              "normal_force": (normal, "N"),
              "parallel_component": (parallel, "N"),
              "friction_force": (min(friction, parallel), "N"),
              "weight": (weight, "N")}
    out = _multi("incline", fields, digits, rounding,
                 primary="acceleration")
    out["slides"] = slides
    return out


def _op_centripetal(kw, digits, rounding):
    _only(kw, ("mass", "radius", "speed", "v", "angular_speed", "omega"))
    m = _mass(kw)
    r = _pos(_get(kw, "radius", required=True), "radius")
    v = _get(kw, "speed", "v")
    omega = _get(kw, "angular_speed", "omega")
    if (v is None) == (omega is None):
        raise StatsError("centripetal needs exactly one of speed, "
                         "angular_speed")
    if v is None:
        v = abs(omega) * r
    _nonneg(v, "speed")
    accel = v * v / r
    return _multi("centripetal",
                  {"force": (m * accel, "N"),
                   "acceleration": (accel, "m/s^2"),
                   "speed": (v, "m/s"),
                   "angular_speed": (v / r, "rad/s")},
                  digits, rounding, primary="force")


def _op_torque(kw, digits, rounding):
    _only(kw, ("force", "lever_arm", "radius", "angle_deg", "angle_rad"))
    f = _get(kw, "force", required=True)
    r = _nonneg(_get(kw, "lever_arm", "radius", required=True), "lever_arm")
    theta = _angle_rad(kw, default=90.0)
    return _finish("torque", r * f * math.sin(theta), "N*m", digits,
                   rounding, {"force": f, "lever_arm": r})


def _op_spring_force(kw, digits, rounding):
    _only(kw, ("spring_constant", "k", "displacement", "x"))
    k = _pos(_get(kw, "spring_constant", "k", required=True),
             "spring_constant")
    x = _get(kw, "displacement", "x", required=True)
    return _finish("spring_force", -k * x, "N", digits, rounding,
                   {"spring_constant": k, "displacement": x,
                    "magnitude": abs(k * x)})


def _op_kinetic_energy(kw, digits, rounding):
    _only(kw, ("mass", "speed", "v", "velocity"))
    m = _mass(kw)
    v = _get(kw, "speed", "v", "velocity", required=True)
    return _finish("kinetic_energy", 0.5 * m * v * v, "J", digits,
                   rounding, {"mass": m, "speed": abs(v)})


def _op_potential_energy(kw, digits, rounding):
    _only(kw, ("mass", "height", "g"))
    m, g = _mass(kw), _g(kw)
    h = _get(kw, "height", required=True)
    return _finish("potential_energy", m * g * h, "J", digits, rounding,
                   {"mass": m, "height": h, "g": g})


def _op_elastic_pe(kw, digits, rounding):
    _only(kw, ("spring_constant", "k", "displacement", "x"))
    k = _pos(_get(kw, "spring_constant", "k", required=True),
             "spring_constant")
    x = _get(kw, "displacement", "x", required=True)
    return _finish("elastic_potential_energy", 0.5 * k * x * x, "J",
                   digits, rounding,
                   {"spring_constant": k, "displacement": x})


def _op_mechanical_energy(kw, digits, rounding):
    _only(kw, ("mass", "speed", "v", "height", "g"))
    m, g = _mass(kw), _g(kw)
    v = _get(kw, "speed", "v", required=True)
    h = _get(kw, "height", required=True)
    ke, pe = 0.5 * m * v * v, m * g * h
    return _finish("mechanical_energy", ke + pe, "J", digits, rounding,
                   {"kinetic_energy": ke, "potential_energy": pe})


def _op_work(kw, digits, rounding):
    _only(kw, ("force", "distance", "angle_deg", "angle_rad"))
    f = _get(kw, "force", required=True)
    d = _get(kw, "distance", required=True)
    theta = _angle_rad(kw, default=0.0)
    return _finish("work", f * d * math.cos(theta), "J", digits, rounding,
                   {"force": f, "distance": d})


def _op_power(kw, digits, rounding):
    _only(kw, ("work", "energy", "time", "force", "speed", "v"))
    w = _get(kw, "work", "energy")
    t = _get(kw, "time")
    f, v = _get(kw, "force"), _get(kw, "speed", "v")
    if w is not None or t is not None:
        if w is None or t is None or f is not None or v is not None:
            raise StatsError("power needs work+time or force+speed")
        _pos(t, "time")
        p = w / t
    elif f is not None and v is not None:
        p = f * v
    else:
        raise StatsError("power needs work+time or force+speed")
    return _finish("power", p, "W", digits, rounding)


def _op_efficiency(kw, digits, rounding):
    _only(kw, ("useful", "total", "useful_output", "total_input"))
    useful = _nonneg(_get(kw, "useful", "useful_output", required=True),
                     "useful")
    total = _pos(_get(kw, "total", "total_input", required=True), "total")
    if useful > total:
        raise StatsError("useful cannot exceed total (efficiency > 100%)")
    pct = useful / total * 100
    return _finish("efficiency", pct, "%", digits, rounding,
                   {"ratio": useful / total},
                   f"{fmt(pct, digits, rounding)}%")


def _op_energy_conservation(kw, digits, rounding):
    _only(kw, ("height_initial", "height_final", "speed_initial", "g",
               "mass"))
    h1 = _get(kw, "height_initial", required=True)
    h2 = _get(kw, "height_final", required=True)
    v1 = _get(kw, "speed_initial", default=0.0)
    g = _g(kw)
    radicand = v1 * v1 + 2 * g * (h1 - h2)
    if radicand < 0:
        raise StatsError("unreachable: not enough energy to reach "
                         "height_final")
    v2 = math.sqrt(radicand)
    extra = {"speed_initial": v1, "height_initial": h1, "height_final": h2}
    if kw.get("mass") is not None:
        m = _mass(kw)
        extra.update(mass=m, kinetic_energy_final=0.5 * m * v2 * v2,
                     potential_energy_final=m * g * h2,
                     total_energy=0.5 * m * v1 * v1 + m * g * h1)
    return _finish("energy_conservation", v2, "m/s", digits, rounding,
                   extra)


def _op_momentum(kw, digits, rounding):
    _only(kw, ("mass", "velocity", "v", "speed"))
    m = _mass(kw)
    v = _get(kw, "velocity", "v", "speed", required=True)
    return _finish("momentum", m * v, "kg*m/s", digits, rounding,
                   {"mass": m, "velocity": v})


def _op_impulse(kw, digits, rounding):
    _only(kw, ("force", "time", "mass", "delta_v", "v_initial", "v_final"))
    if kw.get("force") is not None or kw.get("time") is not None:
        f = _get(kw, "force", required=True)
        t = _nonneg(_get(kw, "time", required=True), "time")
        if kw.get("mass") is not None:
            raise StatsError("impulse: give force+time or mass+delta_v, "
                             "not both")
        return _finish("impulse", f * t, "N*s", digits, rounding,
                       {"force": f, "time": t})
    m = _mass(kw)
    if kw.get("delta_v") is not None:
        dv = _get(kw, "delta_v")
    else:
        dv = (_get(kw, "v_final", required=True)
              - _get(kw, "v_initial", required=True))
    return _finish("impulse", m * dv, "N*s", digits, rounding,
                   {"mass": m, "delta_v": dv})


def _collision(kw, digits, rounding, op, restitution):
    _only(kw, ("m1", "v1", "m2", "v2", "restitution", "e"))
    m1 = _pos(_get(kw, "m1", required=True), "m1")
    m2 = _pos(_get(kw, "m2", required=True), "m2")
    v1 = _get(kw, "v1", required=True)
    v2 = _get(kw, "v2", required=True)
    if restitution is None:
        restitution = _get(kw, "restitution", "e", default=1.0)
    elif kw.get("restitution") is not None or kw.get("e") is not None:
        raise StatsError(f"{op} fixes restitution; use collision to set it")
    if not 0 <= restitution <= 1:
        raise StatsError("restitution must be in [0, 1]")
    total_m = m1 + m2
    p_before = m1 * v1 + m2 * v2
    v1f = (p_before + m2 * restitution * (v2 - v1)) / total_m
    v2f = (p_before + m1 * restitution * (v1 - v2)) / total_m
    ke_before = 0.5 * m1 * v1 ** 2 + 0.5 * m2 * v2 ** 2
    ke_after = 0.5 * m1 * v1f ** 2 + 0.5 * m2 * v2f ** 2
    fields = {"v1_final": (v1f, "m/s"), "v2_final": (v2f, "m/s"),
              "momentum_before": (p_before, "kg*m/s"),
              "momentum_after": (m1 * v1f + m2 * v2f, "kg*m/s"),
              "kinetic_energy_before": (ke_before, "J"),
              "kinetic_energy_after": (ke_after, "J"),
              "kinetic_energy_loss": (ke_before - ke_after, "J")}
    out = _multi(op, fields, digits, rounding)
    out["restitution"] = restitution
    return out


def _op_center_of_mass(kw, digits, rounding):
    _only(kw, ("masses", "positions"))
    masses, positions = kw.get("masses"), kw.get("positions")
    if not isinstance(masses, list) or not isinstance(positions, list) \
            or not masses or len(masses) != len(positions) \
            or len(masses) > 10000:
        raise StatsError("masses/positions must be equal-length non-empty "
                         "lists")
    ms = [_pos(num(m, f"masses[{i}]"), f"masses[{i}]")
          for i, m in enumerate(masses)]
    xs = [num(x, f"positions[{i}]") for i, x in enumerate(positions)]
    return _finish("center_of_mass",
                   sum(m * x for m, x in zip(ms, xs)) / sum(ms), "m",
                   digits, rounding, {"total_mass": sum(ms)})


def _op_angular_kinematics(kw, digits, rounding):
    _only(kw, ("theta", "omega0", "omega", "alpha", "t"))
    rename = {"theta": "s", "omega0": "u", "omega": "v", "alpha": "a",
              "t": "t"}
    given = {rename[k]: num(kw[k], k) for k in kw if kw[k] is not None}
    if len(given) < 3:
        raise StatsError("angular_kinematics needs at least 3 of "
                         "theta,omega0,omega,alpha,t")
    full, sols = _suvat_solve(given)
    back = {v: k for k, v in rename.items()}
    units = {"theta": "rad", "omega0": "rad/s", "omega": "rad/s",
             "alpha": "rad/s^2", "t": "s"}
    fields = {back[k]: (full[k], units[back[k]])
              for k in ("s", "u", "v", "a", "t")}
    out = _multi("angular_kinematics", fields, digits, rounding)
    if len(sols) > 1:
        out["solutions"] = [{back[k]: d[k] for k in d} for d in sols]
    return out


def _op_moment_of_inertia(kw, digits, rounding):
    _only(kw, ("shape", "mass", "radius", "length", "width", "height",
               "inner_radius", "outer_radius"))
    shape = kw.get("shape")
    if not isinstance(shape, str):
        raise StatsError("shape must be a string")
    m = _mass(kw)

    def dim(name, *aliases):
        return _pos(_get(kw, name, *aliases, required=True), name)

    if shape == "point_mass":
        inertia = m * dim("radius") ** 2
    elif shape in ("hoop", "ring", "hollow_cylinder_thin"):
        inertia = m * dim("radius") ** 2
    elif shape in ("disk", "solid_cylinder", "solid_disk"):
        inertia = 0.5 * m * dim("radius") ** 2
    elif shape == "hollow_cylinder":
        ri, ro = dim("inner_radius"), dim("outer_radius")
        if ri >= ro:
            raise StatsError("inner_radius must be < outer_radius")
        inertia = 0.5 * m * (ri ** 2 + ro ** 2)
    elif shape == "solid_sphere":
        inertia = 0.4 * m * dim("radius") ** 2
    elif shape == "hollow_sphere":
        inertia = (2 / 3) * m * dim("radius") ** 2
    elif shape in ("rod_center", "rod"):
        inertia = m * dim("length") ** 2 / 12
    elif shape == "rod_end":
        inertia = m * dim("length") ** 2 / 3
    elif shape == "rectangular_plate":
        w, h = dim("width"), dim("height")
        inertia = m * (w * w + h * h) / 12
    else:
        raise StatsError(f"unknown shape {shape!r}; one of point_mass, "
                         "hoop, disk, solid_cylinder, hollow_cylinder, "
                         "solid_sphere, hollow_sphere, rod_center, "
                         "rod_end, rectangular_plate")
    return _finish("moment_of_inertia", inertia, "kg*m^2", digits,
                   rounding, {"shape": shape, "mass": m})


def _inertia(kw):
    return _pos(_get(kw, "inertia", "moment_of_inertia", "I",
                     required=True), "inertia")


def _op_rotational_ke(kw, digits, rounding):
    _only(kw, ("inertia", "moment_of_inertia", "I",
               "angular_speed", "omega"))
    inertia = _inertia(kw)
    omega = _get(kw, "angular_speed", "omega", required=True)
    return _finish("rotational_kinetic_energy",
                   0.5 * inertia * omega * omega, "J", digits, rounding,
                   {"inertia": inertia, "angular_speed": omega})


def _op_angular_momentum(kw, digits, rounding):
    _only(kw, ("inertia", "moment_of_inertia", "I", "angular_speed",
               "omega", "mass", "speed", "v", "radius"))
    if kw.get("mass") is not None:
        m, r = _mass(kw), _pos(_get(kw, "radius", required=True), "radius")
        v = _get(kw, "speed", "v", required=True)
        return _finish("angular_momentum", m * v * r, "kg*m^2/s", digits,
                       rounding, {"mass": m, "speed": v, "radius": r})
    inertia = _inertia(kw)
    omega = _get(kw, "angular_speed", "omega", required=True)
    return _finish("angular_momentum", inertia * omega, "kg*m^2/s",
                   digits, rounding,
                   {"inertia": inertia, "angular_speed": omega})


def _op_angular_acceleration(kw, digits, rounding):
    _only(kw, ("torque", "inertia", "moment_of_inertia", "I"))
    torque = _get(kw, "torque", required=True)
    inertia = _inertia(kw)
    return _finish("angular_acceleration", torque / inertia, "rad/s^2",
                   digits, rounding,
                   {"torque": torque, "inertia": inertia})


def _op_tangential_velocity(kw, digits, rounding):
    _only(kw, ("angular_speed", "omega", "radius"))
    omega = _get(kw, "angular_speed", "omega", required=True)
    r = _pos(_get(kw, "radius", required=True), "radius")
    return _finish("tangential_velocity", omega * r, "m/s", digits,
                   rounding, {"angular_speed": omega, "radius": r})


_ROLLING_BETA = {"hoop": 1.0, "ring": 1.0, "hollow_cylinder": 1.0,
                 "disk": 0.5, "solid_cylinder": 0.5,
                 "solid_sphere": 0.4, "hollow_sphere": 2 / 3}


def _op_rolling(kw, digits, rounding):
    _only(kw, ("mass", "radius", "shape", "beta", "speed", "v",
               "height", "g"))
    m = _mass(kw)
    r = _pos(_get(kw, "radius", required=True), "radius")
    shape, beta = kw.get("shape"), _get(kw, "beta")
    if (shape is None) == (beta is None):
        raise StatsError("rolling needs exactly one of shape, beta "
                         "(beta = I/(m r^2))")
    if shape is not None:
        if shape not in _ROLLING_BETA:
            raise StatsError(f"rolling shape must be one of "
                             f"{sorted(_ROLLING_BETA)}")
        beta = _ROLLING_BETA[shape]
    _nonneg(beta, "beta")
    speed, height = _get(kw, "speed", "v"), _get(kw, "height")
    if (speed is None) == (height is None):
        raise StatsError("rolling needs exactly one of speed, height "
                         "(height = drop height, starting from rest)")
    if height is not None:
        _nonneg(height, "height")
        speed = math.sqrt(2 * _g(kw) * height / (1 + beta))
    _nonneg(speed, "speed")
    ke_trans = 0.5 * m * speed ** 2
    ke_rot = 0.5 * beta * m * speed ** 2
    fields = {"speed": (speed, "m/s"),
              "angular_speed": (speed / r, "rad/s"),
              "kinetic_energy": (ke_trans + ke_rot, "J"),
              "translational_kinetic_energy": (ke_trans, "J"),
              "rotational_kinetic_energy": (ke_rot, "J"),
              "inertia": (beta * m * r * r, "kg*m^2")}
    out = _multi("rolling", fields, digits, rounding, primary="speed")
    out["beta"] = beta
    return out


def _central(kw):
    """(central_mass, radius) from radius or altitude+body_radius."""
    mass = _pos(_get(kw, "central_mass", "M", required=True),
                "central_mass")
    if kw.get("radius") is not None:
        if kw.get("altitude") is not None:
            raise StatsError("give radius or altitude+body_radius, not both")
        radius = _pos(_get(kw, "radius"), "radius")
    elif kw.get("altitude") is not None:
        altitude = _nonneg(_get(kw, "altitude"), "altitude")
        body = _pos(_get(kw, "body_radius", required=True), "body_radius")
        radius = body + altitude
    else:
        raise StatsError("missing required parameter: radius "
                         "(or altitude+body_radius)")
    return mass, radius


def _op_gravitational_force(kw, digits, rounding):
    _only(kw, ("m1", "m2", "distance", "r"))
    m1 = _pos(_get(kw, "m1", required=True), "m1")
    m2 = _pos(_get(kw, "m2", required=True), "m2")
    r = _pos(_get(kw, "distance", "r", required=True), "distance")
    return _finish("gravitational_force", G_CONST * m1 * m2 / (r * r),
                   "N", digits, rounding, {"m1": m1, "m2": m2,
                                            "distance": r})


def _op_gravitational_pe(kw, digits, rounding):
    _only(kw, ("m1", "m2", "distance", "r"))
    m1 = _pos(_get(kw, "m1", required=True), "m1")
    m2 = _pos(_get(kw, "m2", required=True), "m2")
    r = _pos(_get(kw, "distance", "r", required=True), "distance")
    return _finish("gravitational_potential_energy",
                   -G_CONST * m1 * m2 / r, "J", digits, rounding,
                   {"m1": m1, "m2": m2, "distance": r})


def _op_orbital_velocity(kw, digits, rounding):
    _only(kw, ("central_mass", "M", "radius", "altitude", "body_radius"))
    mass, r = _central(kw)
    return _finish("orbital_velocity", math.sqrt(G_CONST * mass / r),
                   "m/s", digits, rounding,
                   {"central_mass": mass, "radius": r})


def _op_orbital_period(kw, digits, rounding):
    _only(kw, ("central_mass", "M", "radius", "altitude", "body_radius"))
    mass, r = _central(kw)
    period = 2 * math.pi * math.sqrt(r ** 3 / (G_CONST * mass))
    return _multi("orbital_period",
                  {"period": (period, "s"),
                   "orbital_velocity": (math.sqrt(G_CONST * mass / r),
                                        "m/s"),
                   "radius": (r, "m")},
                  digits, rounding, primary="period")


def _op_escape_velocity(kw, digits, rounding):
    _only(kw, ("central_mass", "M", "radius", "altitude", "body_radius"))
    mass, r = _central(kw)
    return _finish("escape_velocity",
                   math.sqrt(2 * G_CONST * mass / r), "m/s", digits,
                   rounding, {"central_mass": mass, "radius": r})


def _op_surface_gravity(kw, digits, rounding):
    _only(kw, ("central_mass", "M", "radius"))
    mass = _pos(_get(kw, "central_mass", "M", required=True),
                "central_mass")
    r = _pos(_get(kw, "radius", required=True), "radius")
    return _finish("surface_gravity", G_CONST * mass / (r * r), "m/s^2",
                   digits, rounding, {"central_mass": mass, "radius": r})


def _op_gravity_at_altitude(kw, digits, rounding):
    _only(kw, ("altitude", "central_mass", "M", "body_radius",
               "surface_gravity", "g_surface"))
    altitude = _nonneg(_get(kw, "altitude", required=True), "altitude")
    body = _pos(_get(kw, "body_radius", required=True), "body_radius")
    if kw.get("central_mass") is not None or kw.get("M") is not None:
        mass = _pos(_get(kw, "central_mass", "M"), "central_mass")
        g = G_CONST * mass / (body + altitude) ** 2
    else:
        g_surface = _pos(_get(kw, "surface_gravity", "g_surface",
                              required=True), "surface_gravity")
        g = g_surface * (body / (body + altitude)) ** 2
    return _finish("gravity_at_altitude", g, "m/s^2", digits, rounding,
                   {"altitude": altitude, "body_radius": body})


def _op_pressure(kw, digits, rounding):
    _only(kw, ("force", "area"))
    f = _get(kw, "force", required=True)
    area = _pos(_get(kw, "area", required=True), "area")
    return _finish("pressure", f / area, "Pa", digits, rounding,
                   {"force": f, "area": area})


def _op_density(kw, digits, rounding):
    _only(kw, ("mass", "volume"))
    m = _mass(kw)
    volume = _pos(_get(kw, "volume", required=True), "volume")
    return _finish("density", m / volume, "kg/m^3", digits, rounding,
                   {"mass": m, "volume": volume})


def _density(kw):
    return _pos(_get(kw, "density", "rho", required=True), "density")


def _op_hydrostatic(kw, digits, rounding):
    _only(kw, ("density", "rho", "depth", "g", "surface_pressure"))
    rho, g = _density(kw), _g(kw)
    depth = _nonneg(_get(kw, "depth", required=True), "depth")
    surface = _nonneg(_get(kw, "surface_pressure", default=0.0),
                      "surface_pressure")
    gauge = rho * g * depth
    return _multi("hydrostatic_pressure",
                  {"pressure": (surface + gauge, "Pa"),
                   "gauge_pressure": (gauge, "Pa"),
                   "surface_pressure": (surface, "Pa")},
                  digits, rounding, primary="pressure")


def _op_buoyancy(kw, digits, rounding):
    _only(kw, ("density", "rho", "volume", "g"))
    rho, g = _density(kw), _g(kw)
    volume = _nonneg(_get(kw, "volume", required=True), "volume")
    return _finish("buoyancy", rho * volume * g, "N", digits, rounding,
                   {"density": rho, "volume": volume, "g": g})


def _op_flow_rate(kw, digits, rounding):
    _only(kw, ("area", "speed", "v", "velocity"))
    area = _pos(_get(kw, "area", required=True), "area")
    v = _get(kw, "speed", "v", "velocity", required=True)
    return _finish("flow_rate", area * v, "m^3/s", digits, rounding,
                   {"area": area, "speed": v})


def _area(kw, n):
    area, diameter = kw.get(f"area{n}"), kw.get(f"diameter{n}")
    if (area is None) == (diameter is None):
        raise StatsError(f"continuity needs exactly one of area{n}, "
                         f"diameter{n}")
    if area is not None:
        return _pos(num(area, f"area{n}"), f"area{n}")
    d = _pos(num(diameter, f"diameter{n}"), f"diameter{n}")
    return math.pi * d * d / 4


def _op_continuity(kw, digits, rounding):
    _only(kw, ("area1", "diameter1", "velocity1", "v1",
               "area2", "diameter2"))
    a1, a2 = _area(kw, 1), _area(kw, 2)
    v1 = _get(kw, "velocity1", "v1", required=True)
    v2 = a1 * v1 / a2
    return _multi("continuity",
                  {"velocity2": (v2, "m/s"),
                   "flow_rate": (a1 * v1, "m^3/s"),
                   "area1": (a1, "m^2"), "area2": (a2, "m^2")},
                  digits, rounding, primary="velocity2")


def _op_bernoulli(kw, digits, rounding):
    _only(kw, ("density", "rho", "pressure1", "p1", "velocity1", "v1",
               "pressure2", "p2", "velocity2", "v2",
               "height1", "h1", "height2", "h2", "g"))
    rho, g = _density(kw), _g(kw)
    p1 = _get(kw, "pressure1", "p1", required=True)
    v1 = _get(kw, "velocity1", "v1", required=True)
    p2 = _get(kw, "pressure2", "p2")
    v2 = _get(kw, "velocity2", "v2")
    if (p2 is None) == (v2 is None):
        raise StatsError("bernoulli needs exactly one of pressure2, "
                         "velocity2 (the other is solved for)")
    h1 = _get(kw, "height1", "h1", default=0.0)
    h2 = _get(kw, "height2", "h2", default=0.0)
    if p2 is None:
        p2 = p1 + 0.5 * rho * (v1 ** 2 - v2 ** 2) + rho * g * (h1 - h2)
        primary = ("pressure2", (p2, "Pa"))
    else:
        radicand = v1 ** 2 + 2 * (p1 - p2) / rho + 2 * g * (h1 - h2)
        if radicand < 0:
            raise StatsError("no real velocity2: pressure2 too high for "
                             "the given state")
        v2 = math.sqrt(radicand)
        primary = ("velocity2", (v2, "m/s"))
    fields = {primary[0]: primary[1],
              "pressure1": (p1, "Pa"), "velocity1": (v1, "m/s"),
              "pressure2": (p2, "Pa"), "velocity2": (v2, "m/s"),
              "density": (rho, "kg/m^3")}
    # Keep primary first, no duplicate keys (dict keeps first position).
    return _multi("bernoulli", fields, digits, rounding,
                  primary=primary[0])


def _op_poiseuille(kw, digits, rounding):
    _only(kw, ("radius", "length", "viscosity", "pressure_drop"))
    r = _pos(_get(kw, "radius", required=True), "radius")
    length = _pos(_get(kw, "length", required=True), "length")
    eta = _pos(_get(kw, "viscosity", required=True), "viscosity")
    dp = _get(kw, "pressure_drop", required=True)
    q = math.pi * r ** 4 * dp / (8 * eta * length)
    return _finish("poiseuille", q, "m^3/s", digits, rounding,
                   {"radius": r, "length": length, "viscosity": eta,
                    "pressure_drop": dp})


def _op_reynolds(kw, digits, rounding):
    _only(kw, ("density", "rho", "speed", "v", "velocity",
               "length", "diameter", "viscosity"))
    rho = _density(kw)
    v = _nonneg(_get(kw, "speed", "v", "velocity", required=True), "speed")
    length = _pos(_get(kw, "length", "diameter", required=True), "length")
    eta = _pos(_get(kw, "viscosity", required=True), "viscosity")
    re = rho * v * length / eta
    regime = ("laminar" if re < 2300 else
              "transitional" if re < 4000 else "turbulent")
    out = _finish("reynolds", re, "", digits, rounding,
                  {"density": rho, "speed": v, "length": length,
                   "viscosity": eta, "regime": regime},
                  f"Re = {fmt(re, digits, rounding)} ({regime})")
    return out


def _op_torricelli(kw, digits, rounding):
    _only(kw, ("height", "g"))
    h = _nonneg(_get(kw, "height", required=True), "height")
    return _finish("torricelli", math.sqrt(2 * _g(kw) * h), "m/s",
                   digits, rounding, {"height": h})


def _shm_fields(period):
    freq = 1 / period
    return {"period": (period, "s"), "frequency": (freq, "Hz"),
            "angular_frequency": (2 * math.pi * freq, "rad/s")}


def _op_pendulum(kw, digits, rounding):
    _only(kw, ("length", "g", "mass"))
    length = _pos(_get(kw, "length", required=True), "length")
    g = _g(kw)
    fields = _shm_fields(2 * math.pi * math.sqrt(length / g))
    fields["length"] = (length, "m")
    out = _multi("pendulum", fields, digits, rounding, primary="period")
    out["note"] = "small-angle approximation"
    return out


def _op_spring_shm(kw, digits, rounding):
    _only(kw, ("mass", "spring_constant", "k", "amplitude"))
    m = _mass(kw)
    k = _pos(_get(kw, "spring_constant", "k", required=True),
             "spring_constant")
    omega = math.sqrt(k / m)
    fields = _shm_fields(2 * math.pi / omega)
    if kw.get("amplitude") is not None:
        amp = _nonneg(_get(kw, "amplitude"), "amplitude")
        fields["max_speed"] = (omega * amp, "m/s")
        fields["max_acceleration"] = (omega ** 2 * amp, "m/s^2")
        fields["total_energy"] = (0.5 * k * amp ** 2, "J")
    return _multi("spring_shm", fields, digits, rounding, primary="period")


def _op_shm_energy(kw, digits, rounding):
    _only(kw, ("spring_constant", "k", "mass", "angular_frequency",
               "omega", "amplitude"))
    amp = _nonneg(_get(kw, "amplitude", required=True), "amplitude")
    if kw.get("spring_constant") is not None or kw.get("k") is not None:
        if kw.get("mass") is not None:
            raise StatsError("shm_energy: spring_constant+amplitude or "
                             "mass+angular_frequency+amplitude")
        k = _pos(_get(kw, "spring_constant", "k"), "spring_constant")
        energy = 0.5 * k * amp ** 2
    else:
        m = _mass(kw)
        omega = _pos(_get(kw, "angular_frequency", "omega",
                          required=True), "angular_frequency")
        energy = 0.5 * m * omega ** 2 * amp ** 2
    return _finish("shm_energy", energy, "J", digits, rounding,
                   {"amplitude": amp})


def _op_frequency_period(kw, digits, rounding):
    _only(kw, ("frequency", "period"))
    freq, period = _get(kw, "frequency"), _get(kw, "period")
    if (freq is None) == (period is None):
        raise StatsError("frequency_period needs exactly one of "
                         "frequency, period")
    if period is None:
        period = 1 / _pos(freq, "frequency")
    else:
        _pos(period, "period")
    return _multi("frequency_period", _shm_fields(period), digits,
                  rounding, primary="period" if freq is not None
                  else "frequency")


_OPS = {
    "constants": _op_constants,
    "suvat": _op_suvat,
    "projectile": _op_projectile,
    "force": _op_force,
    "newton_second": _op_force,
    "weight": _op_weight,
    "net_force": _op_net_force,
    "friction": _op_friction,
    "incline": _op_incline,
    "centripetal": _op_centripetal,
    "torque": _op_torque,
    "spring_force": _op_spring_force,
    "kinetic_energy": _op_kinetic_energy,
    "potential_energy": _op_potential_energy,
    "elastic_potential_energy": _op_elastic_pe,
    "mechanical_energy": _op_mechanical_energy,
    "work": _op_work,
    "power": _op_power,
    "efficiency": _op_efficiency,
    "energy_conservation": _op_energy_conservation,
    "momentum": _op_momentum,
    "impulse": _op_impulse,
    "collision": lambda kw, d, r: _collision(kw, d, r, "collision", None),
    "collision_elastic": lambda kw, d, r: _collision(
        kw, d, r, "collision_elastic", 1.0),
    "collision_inelastic": lambda kw, d, r: _collision(
        kw, d, r, "collision_inelastic", 0.0),
    "center_of_mass": _op_center_of_mass,
    "angular_kinematics": _op_angular_kinematics,
    "moment_of_inertia": _op_moment_of_inertia,
    "rotational_kinetic_energy": _op_rotational_ke,
    "angular_momentum": _op_angular_momentum,
    "angular_acceleration": _op_angular_acceleration,
    "tangential_velocity": _op_tangential_velocity,
    "rolling": _op_rolling,
    "gravitational_force": _op_gravitational_force,
    "gravitation": _op_gravitational_force,
    "gravitational_potential_energy": _op_gravitational_pe,
    "orbital_velocity": _op_orbital_velocity,
    "orbital_period": _op_orbital_period,
    "escape_velocity": _op_escape_velocity,
    "surface_gravity": _op_surface_gravity,
    "gravity_at_altitude": _op_gravity_at_altitude,
    "pressure": _op_pressure,
    "density": _op_density,
    "hydrostatic_pressure": _op_hydrostatic,
    "buoyancy": _op_buoyancy,
    "flow_rate": _op_flow_rate,
    "continuity": _op_continuity,
    "bernoulli": _op_bernoulli,
    "poiseuille": _op_poiseuille,
    "reynolds": _op_reynolds,
    "torricelli": _op_torricelli,
    "pendulum": _op_pendulum,
    "spring_shm": _op_spring_shm,
    "shm_energy": _op_shm_energy,
    "frequency_period": _op_frequency_period,
}


def physics(op, digits=None, rounding="half_even", **kw):
    """Dispatch a classical-mechanics op. See module docstring."""
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if isinstance(digits, bool):
        raise StatsError("digits must be an integer 0..15")
    fmt(0.0, digits, rounding)  # validates digits eagerly
    if not isinstance(op, str) or op not in _OPS:
        raise StatsError(f"unknown physics op {op!r}; one of "
                         f"{sorted(_OPS)}")
    return _OPS[op](kw, digits, rounding)
