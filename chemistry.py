#!/usr/bin/env python3
"""Chemistry calculations. Stdlib only, deterministic, no network.

Conventions follow core.py/physics.py: StatsError on any bad or
physically impossible input (fail loud, never guess), JSON-serialisable
dicts with `result`, `unit`, `op`, and a `formatted` string naming the
unit, rounding once at formatting via `digits`/`rounding`. Field names
carry their units (mass_g, volume_l, temperature_k, ...).

Entry point: chemistry(op, digits=None, rounding="half_even", **kw)

Element data (versioned): ELEMENT_DATA_VERSION = "CIAAW-2021-abridged".
Atomic weights are the CIAAW 2021 abridged standard atomic weights
(conventional values for elements with isotopic intervals). Elements
with no standard atomic weight (Tc, Pm, Po, ...) carry the mass number
of a long-lived isotope in brackets in the source table; those entries
are flagged `standard_atomic_weight: false` and molar masses using
them are approximate by construction. Ion molar masses ignore the
electron mass (<= ~0.00055 g/mol per unit charge).

Formula grammar:
  H2O  Ca(OH)2  K4[Fe(CN)6]  Al2(SO4)3        (), [], {} nest freely
  CuSO4·5H2O  CuSO4.5H2O  CaSO4·0.5H2O        hydrates: ·, •, *, .
  SO4^2-  NH4^+  [Fe(CN)6]^4-                 charge, explicit ^ form
  Ca2+  OH-  Fe3+                             charge, bare suffix form
  2H2O                                        leading coefficient
  H₂O  SO₄²⁻                                  unicode sub/superscripts
Element symbols are case-sensitive (Co != CO). Bare-charge
disambiguation: NH4+ / MnO4- keep their subscript (charge 1), while
Ca2+ / [Fe(CN)6]4- (single element or bracketed group before the
digit) read it as the charge, and a multi-digit run splits its last
digit off as the charge (SO42-, CO32-, PO43-). A space before the
charge also works (SO4 2-). O2- is oxide (O^2-); write superoxide
as O2^-. Anything ambiguous takes the explicit ^ form. Subscripts are
positive integers; hydrate/leading coefficients may be decimal.

Ops:
  constants            [name] -> one constant, or all if omitted
  element              symbol | name | atomic_number (exactly one)
  elements             [query] -> matching elements (all 118 if omitted)
  parse_formula        formula -> composition, charge, empirical/Hill
  molar_mass           formula -> g/mol + composition + mass percents
  composition          alias of molar_mass (mass-percent emphasis)
  mass_percent         formula, element -> percent by mass
  empirical_formula    formula | composition (dict of counts)
  empirical_from_percent  composition_percent (dict element -> %)
  molecular_formula    empirical_formula, molar_mass_g_per_mol
  amount               any consistent set of mass_g, moles, particles,
                       with formula | molar_mass_g_per_mol for mass
  limiting_reagent     reactants, [products] -> extent, limiting,
                       theoretical yields, leftovers (see below)
  percent_yield        theoretical_*, actual_* (mass_g or moles), or
                       reactants+products+actual product amount
  stoichiometric_conversion  source, target species dicts (see below)
  balance_check        reactants, products (coefficients honoured)
  balance_equation     reactants, products (formula strings) ->
                       smallest positive integer coefficients
  molarity             consistent set of moles, mass_g (+formula),
                       molarity_mol_per_l, volume_l
  dilution             3+ of initial/final concentration+volume
                       (c1, v1_l, c2, v2_l aliases accepted)
  molality             moles | mass_g+formula, solvent_mass_kg
  ph                   exactly one of ph, poh,
                       h_concentration_mol_per_l,
                       oh_concentration_mol_per_l [, ion_product_kw]
  strong_acid_ph       concentration_mol_per_l [, protons=1, kw]
  strong_base_ph       concentration_mol_per_l [, hydroxides=1, kw]
  weak_acid_ph         concentration_mol_per_l, ka | pka [, kw]
  weak_base_ph         concentration_mol_per_l, kb | pkb [, kw]
  buffer_ph            pka | ka, acid/base concentration or moles
  acid_constant        ka xor pka;  base_constant: kb xor pkb
  strong_acid_base_mix h_moles, oh_moles, total_volume_l [, kw]
  titration_volume     acid/base concentration + one volume
                       [, protons, hydroxides]
  reaction_quotient    reactants, products (concentrations) [, k]
                       -> Q and direction vs k if given
  equilibrium_extent   reactants, products (initial concentrations),
                       k -> equilibrium concentrations (ICE solve)
  delta_g_from_k       k [, temperature_k=298.15] -> kJ/mol
  k_from_delta_g       delta_g_kj_per_mol [, temperature_k]
  kp_kc                kc xor kp, delta_n_gas [, temperature_k]
  vant_hoff            k1, temperature1_k, temperature2_k,
                       delta_h_j_per_mol -> k2
  gibbs_free_energy    delta_h_j_per_mol, delta_s_j_per_mol_k
                       [, temperature_k]
  nernst               standard_potential_v, electrons,
                       reaction_quotient [, temperature_k]
  cell_potential       cathode_standard_potential_v,
                       anode_standard_potential_v [, electrons,
                       temperature_k]
  radioactive_decay    initial_amount, half_life, elapsed_time
                       (half_life/elapsed share a unit) [, amount_unit]
  decay_time           half_life and fraction_remaining, or
                       initial_amount + remaining_amount
  decay_constant       half_life xor decay_constant -> both
  carbon14_age         fraction_remaining [, half_life_years=5730]
  first_order_kinetics initial_concentration, rate_constant, time
  ideal_gas            3+ of pressure_pa, volume_m3, moles,
                       temperature_k (mass_g+formula may give moles)
  calorimetry          mass_g, specific_heat_j_per_g_k, and
                       delta_t_k or initial/final_temperature_k

Species dicts (limiting_reagent, percent_yield, balance_*,
reaction_quotient, equilibrium_extent, stoichiometric_conversion):
  {"formula": "CH4", "coefficient": 1, "moles": 2}     coefficient
  defaults to 1 and may be fractional (0.5 for 1/2 O2); amount is
  "moles" xor "mass_g" (reactants/source), or
  "concentration_mol_per_l" / "initial_concentration_mol_per_l" for
  equilibrium ops. Omit pure solids/liquids from equilibrium species
  (activity 1); concentrations stand in for activities throughout.

Caps (fail loud past them): formula <= 500 chars, nesting depth <= 16,
subscript <= 100000, total atoms per formula <= 1e6, |charge| <= 100,
species lists <= 50, composition dicts <= 50 entries.
"""
import math
import re
from fractions import Fraction

from core import ROUNDING, StatsError, _out, fmt, num

ELEMENT_DATA_VERSION = "CIAAW-2021-abridged"
ELEMENT_DATA_SOURCE = (
    "CIAAW 2021 abridged standard atomic weights (conventional values); "
    "bracketed mass numbers for elements with no standard atomic weight")

AVOGADRO = 6.02214076e23            # 1/mol, exact SI
GAS_CONSTANT = 8.31446261815324     # J/(mol*K), exact via k_B * N_A
FARADAY = 96485.33212               # C/mol, CODATA 2018
KW_25C = 1.0e-14                    # mol^2/L^2 at 25 C (approx)
STANDARD_TEMPERATURE_K = 298.15

MAX_FORMULA_LENGTH = 500
MAX_DEPTH = 16
MAX_SUBSCRIPT = 100_000
MAX_ATOMS = 1_000_000
MAX_CHARGE = 100
MAX_SPECIES = 50

_CONSTANTS = {
    "avogadro": (AVOGADRO, "1/mol"),
    "avogadro_constant": (AVOGADRO, "1/mol"),
    "gas_constant": (GAS_CONSTANT, "J/(mol*K)"),
    "R": (GAS_CONSTANT, "J/(mol*K)"),
    "faraday": (FARADAY, "C/mol"),
    "faraday_constant": (FARADAY, "C/mol"),
    "kw_25c": (KW_25C, "mol^2/L^2"),
    "ion_product_water_25c": (KW_25C, "mol^2/L^2"),
    "standard_temperature": (STANDARD_TEMPERATURE_K, "K"),
}

# Z symbol name atomic-weight; [x] = no standard atomic weight, mass
# number of a long-lived isotope (CIAAW 2021 abridged table).
_ELEMENT_ROWS = """
1 H Hydrogen 1.008
2 He Helium 4.0026
3 Li Lithium 6.94
4 Be Beryllium 9.0122
5 B Boron 10.81
6 C Carbon 12.011
7 N Nitrogen 14.007
8 O Oxygen 15.999
9 F Fluorine 18.998
10 Ne Neon 20.180
11 Na Sodium 22.990
12 Mg Magnesium 24.305
13 Al Aluminium 26.982
14 Si Silicon 28.085
15 P Phosphorus 30.974
16 S Sulfur 32.06
17 Cl Chlorine 35.45
18 Ar Argon 39.948
19 K Potassium 39.098
20 Ca Calcium 40.078
21 Sc Scandium 44.956
22 Ti Titanium 47.867
23 V Vanadium 50.942
24 Cr Chromium 51.996
25 Mn Manganese 54.938
26 Fe Iron 55.845
27 Co Cobalt 58.933
28 Ni Nickel 58.693
29 Cu Copper 63.546
30 Zn Zinc 65.38
31 Ga Gallium 69.723
32 Ge Germanium 72.630
33 As Arsenic 74.922
34 Se Selenium 78.971
35 Br Bromine 79.904
36 Kr Krypton 83.798
37 Rb Rubidium 85.468
38 Sr Strontium 87.62
39 Y Yttrium 88.906
40 Zr Zirconium 91.224
41 Nb Niobium 92.906
42 Mo Molybdenum 95.95
43 Tc Technetium [98]
44 Ru Ruthenium 101.07
45 Rh Rhodium 102.91
46 Pd Palladium 106.42
47 Ag Silver 107.87
48 Cd Cadmium 112.41
49 In Indium 114.82
50 Sn Tin 118.71
51 Sb Antimony 121.76
52 Te Tellurium 127.60
53 I Iodine 126.90
54 Xe Xenon 131.29
55 Cs Caesium 132.91
56 Ba Barium 137.33
57 La Lanthanum 138.91
58 Ce Cerium 140.12
59 Pr Praseodymium 140.91
60 Nd Neodymium 144.24
61 Pm Promethium [145]
62 Sm Samarium 150.36
63 Eu Europium 151.96
64 Gd Gadolinium 157.25
65 Tb Terbium 158.93
66 Dy Dysprosium 162.50
67 Ho Holmium 164.93
68 Er Erbium 167.26
69 Tm Thulium 168.93
70 Yb Ytterbium 173.05
71 Lu Lutetium 174.97
72 Hf Hafnium 178.49
73 Ta Tantalum 180.95
74 W Tungsten 183.84
75 Re Rhenium 186.21
76 Os Osmium 190.23
77 Ir Iridium 192.22
78 Pt Platinum 195.08
79 Au Gold 196.97
80 Hg Mercury 200.59
81 Tl Thallium 204.38
82 Pb Lead 207.2
83 Bi Bismuth 208.98
84 Po Polonium [209]
85 At Astatine [210]
86 Rn Radon [222]
87 Fr Francium [223]
88 Ra Radium [226]
89 Ac Actinium [227]
90 Th Thorium 232.04
91 Pa Protactinium 231.04
92 U Uranium 238.03
93 Np Neptunium [237]
94 Pu Plutonium [244]
95 Am Americium [243]
96 Cm Curium [247]
97 Bk Berkelium [247]
98 Cf Californium [251]
99 Es Einsteinium [252]
100 Fm Fermium [257]
101 Md Mendelevium [258]
102 No Nobelium [259]
103 Lr Lawrencium [266]
104 Rf Rutherfordium [267]
105 Db Dubnium [268]
106 Sg Seaborgium [269]
107 Bh Bohrium [270]
108 Hs Hassium [277]
109 Mt Meitnerium [278]
110 Ds Darmstadtium [281]
111 Rg Roentgenium [282]
112 Cn Copernicium [285]
113 Nh Nihonium [286]
114 Fl Flerovium [289]
115 Mc Moscovium [290]
116 Lv Livermorium [293]
117 Ts Tennessine [294]
118 Og Oganesson [294]
"""


def _build_elements():
    by_symbol, by_name, by_z = {}, {}, {}
    for line in _ELEMENT_ROWS.strip().splitlines():
        z, symbol, name, weight = line.split()
        standard = not weight.startswith("[")
        rec = {"atomic_number": int(z), "symbol": symbol, "name": name,
               "atomic_weight": float(weight.strip("[]")),
               "standard_atomic_weight": standard,
               "unit": "g/mol",
               "element_data_version": ELEMENT_DATA_VERSION}
        by_symbol[symbol] = rec
        by_name[name.lower()] = rec
        by_z[int(z)] = rec
    # Common spelling variants resolve to the same record.
    for alias, symbol in (("aluminum", "Al"), ("cesium", "Cs"),
                          ("sulphur", "S")):
        by_name[alias] = by_symbol[symbol]
    return by_symbol, by_name, by_z


_ELEMENTS, _ELEMENTS_BY_NAME, _ELEMENTS_BY_Z = _build_elements()


# ------------------------------------------------------------------ helpers
def _only(kw, allowed):
    bad = sorted(set(kw) - set(allowed))
    if bad:
        raise StatsError(f"unknown parameter(s): {', '.join(bad)}")


def _get(kw, *names, default=None, required=False):
    """First present alias wins; two aliases present = error."""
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


def _int_param(kw, name, default=None, lo=1, hi=None):
    v = _get(kw, name, default=default, required=default is None)
    if v != int(v) or v < lo or (hi is not None and v > hi):
        bound = f"{lo}..{hi}" if hi is not None else f">= {lo}"
        raise StatsError(f"{name} must be an integer {bound}")
    return int(v)


def _str_param(kw, name, required=True):
    v = kw.get(name)
    if v is None:
        if required:
            raise StatsError(f"missing required parameter: {name}")
        return None
    if not isinstance(v, str) or not v.strip():
        raise StatsError(f"{name} must be a non-empty string")
    return v


def _close(a, b, name, rel=1e-9):
    if abs(a - b) > rel * max(1.0, abs(a), abs(b)):
        raise StatsError(f"inconsistent inputs: {name} given as {b} "
                         f"but the other values imply {a}")


def _finish(op, result, unit, digits, rounding, extra=None, formatted=None):
    if isinstance(result, (int, float)) and not math.isfinite(result):
        raise StatsError("result is not finite")
    out = {"result": result, "unit": unit, "op": op}
    if extra:
        out.update(extra)
    if formatted is None:
        formatted = f"{fmt(result, digits, rounding)} {unit}".strip()
    return _out(out, formatted)


def _multi(op, fields, digits, rounding, primary=None, extra=None):
    """fields: {name: (value, unit)}; result = primary value or dict."""
    body = {k: v for k, (v, _u) in fields.items()}
    formatted = ", ".join(
        f"{k}={fmt(v, digits, rounding)} {u}".strip()
        for k, (v, u) in fields.items())
    if extra:
        body.update(extra)
    if primary is not None:
        value, unit = fields[primary]
        return _finish(op, value, unit, digits, rounding, body, formatted)
    return _finish(op, dict(body), "", digits, rounding, body, formatted)


def _temperature(kw):
    return _pos(_get(kw, "temperature_k",
                     default=STANDARD_TEMPERATURE_K), "temperature_k")


def _kw_value(kw):
    return _pos(_get(kw, "ion_product_kw", default=KW_25C),
                "ion_product_kw")


# ------------------------------------------------------------- formula parse
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUPERSCRIPTS = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
                 "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
                 "⁺": "+", "⁻": "-"}
_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = set(_OPEN.values())
_HYDRATE_SEPS = {"·", "•", "*", "."}


def _clean_count(v):
    """Int when integral (counts stay JSON ints), else float."""
    return int(v) if float(v).is_integer() else float(v)


class _Parser:
    def __init__(self, text):
        self.s, self.i = text, 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else ""

    def error(self, msg):
        raise StatsError(f"invalid formula {self.s!r}: {msg} "
                         f"(position {self.i})")

    def number(self, integer_only=False):
        start = self.i
        while self.peek().isdigit():
            self.i += 1
        if not integer_only and self.peek() == "." \
                and self.s[self.i + 1:self.i + 2].isdigit():
            self.i += 1
            while self.peek().isdigit():
                self.i += 1
        if self.i == start:
            return None
        text = self.s[start:self.i]
        if integer_only:
            if len(text) > 1 and text.startswith("0"):
                self.error(f"subscript {text!r} has a leading zero")
            value = int(text)
            if value == 0:
                self.error("subscript must be > 0")
            if value > MAX_SUBSCRIPT:
                self.error(f"subscript exceeds cap {MAX_SUBSCRIPT}")
            return value
        value = float(text)
        if value <= 0 or value > MAX_SUBSCRIPT:
            self.error(f"coefficient must be in (0, {MAX_SUBSCRIPT}]")
        return value

    def segment(self, depth):
        """Sequence of element/group items; stops at sep/close/end."""
        counts, items = {}, 0
        while True:
            ch = self.peek()
            if not ch or ch in _CLOSE or ch in _HYDRATE_SEPS:
                break
            if ch in _OPEN:
                if depth >= MAX_DEPTH:
                    self.error(f"nesting deeper than cap {MAX_DEPTH}")
                self.i += 1
                inner = self.segment(depth + 1)
                if self.peek() != _OPEN[ch]:
                    self.error(f"expected {_OPEN[ch]!r} to close {ch!r}")
                self.i += 1
                if not inner:
                    self.error("empty group")
                mult = self.number(integer_only=True) or 1
                for sym, n in inner.items():
                    counts[sym] = counts.get(sym, 0) + n * mult
            elif ch.isupper():
                pair = self.s[self.i:self.i + 2]
                if len(pair) == 2 and pair[1].islower() \
                        and pair in _ELEMENTS:
                    symbol, self.i = pair, self.i + 2
                elif ch in _ELEMENTS:
                    if pair[1:2].islower():
                        self.error(f"unknown element {pair!r}")
                    symbol, self.i = ch, self.i + 1
                else:
                    self.error(f"unknown element {pair!r}")
                mult = self.number(integer_only=True) or 1
                counts[symbol] = counts.get(symbol, 0) + mult
            else:
                self.error(f"unexpected character {ch!r}")
            items += 1
            if sum(counts.values()) > MAX_ATOMS:
                self.error(f"total atoms exceeds cap {MAX_ATOMS}")
        if items == 0:
            return {}
        return counts


def _extract_charge(text):
    """Split a trailing charge off; returns (body, charge)."""
    if "^" in text:
        body, _, tail = text.partition("^")
        if "^" in tail or not body:
            raise StatsError(f"invalid formula {text!r}: misplaced '^'")
        sign = None
        for ch in tail:
            if ch in "+-":
                if sign is not None:
                    raise StatsError(f"invalid charge in formula {text!r}")
                sign = ch
            elif not ch.isdigit():
                raise StatsError(f"invalid charge in formula {text!r}")
        digits = tail.replace("+", "").replace("-", "")
        if sign is None or (digits and tail not in
                            (digits + sign, sign + digits)):
            raise StatsError(f"invalid charge in formula {text!r}; "
                             "use e.g. SO4^2- or NH4^+")
        magnitude = int(digits) if digits else 1
    elif text[-1:] in ("+", "-"):
        sign = text[-1]
        body = text[:-1]
        start = len(body)
        while start > 0 and body[start - 1].isdigit():
            start -= 1
        digits, prefix = body[start:], body[:start]
        if not digits:
            magnitude = 1
        elif not prefix:
            raise StatsError(f"invalid formula {text!r}")
        elif len(digits) >= 2:
            # SO42-, CO32-, PO43-: last digit is the charge magnitude,
            # the rest is the final subscript.
            magnitude, body = int(digits[-1]), prefix + digits[:-1]
            if magnitude == 0:
                raise StatsError(f"invalid formula {text!r}; use the "
                                 "explicit ^ charge form")
        elif prefix[-1] in _CLOSE or prefix in _ELEMENTS:
            # Ca2+, Fe3+, [Fe(CN)6]4-: digit is the charge.
            magnitude, body = int(digits), prefix
        else:
            # NH4+, MnO4-, NO3-: digit is a subscript, charge is 1.
            magnitude = 1
    else:
        return text, 0
    if magnitude == 0 or magnitude > MAX_CHARGE:
        raise StatsError(f"charge magnitude must be 1..{MAX_CHARGE}")
    if not body:
        raise StatsError(f"invalid formula {text!r}")
    return body, magnitude if sign == "+" else -magnitude


def parse_formula(formula):
    """Parse a formula string -> dict with composition (element ->
    count, coefficient and hydrates folded in), charge, coefficient,
    empirical/hill formula strings, total_atoms. Raises StatsError."""
    if not isinstance(formula, str) or not formula.strip():
        raise StatsError("formula must be a non-empty string")
    if len(formula) > MAX_FORMULA_LENGTH:
        raise StatsError(f"formula exceeds cap {MAX_FORMULA_LENGTH} chars")
    spaced = formula.strip()
    match = None
    for pattern in (r"^(.*\S)\s+(\d+)([+-])$", r"^(.*\S)\s+([+-])$"):
        match = re.match(pattern, spaced)
        if match:
            break
    if match:
        groups = match.groups()
        spaced = groups[0] + "^" + "".join(groups[1:])
    text = "".join(spaced.split())           # whitespace is not significant
    text = text.translate(_SUBSCRIPTS)
    # Unicode superscript run at the end is a charge: SO4 + 2- -> ^2-
    j = len(text)
    while j > 0 and text[j - 1] in _SUPERSCRIPTS:
        j -= 1
    if j < len(text):
        tail = "".join(_SUPERSCRIPTS[c] for c in text[j:])
        if "+" not in tail and "-" not in tail:
            raise StatsError(f"invalid formula {formula!r}: superscript "
                             "without a charge sign")
        text = text[:j] + "^" + tail
    if any(c in _SUPERSCRIPTS for c in text):
        raise StatsError(f"invalid formula {formula!r}: misplaced "
                         "superscript")
    body, charge = _extract_charge(text)
    parser = _Parser(body)
    coefficient = parser.number() or 1
    if coefficient != 1 and not parser.peek():
        parser.error("coefficient with no formula after it")
    counts = {}
    segment_coeff = coefficient
    while True:
        segment = parser.segment(0)
        if not segment:
            parser.error("expected an element or group")
        for sym, n in segment.items():
            counts[sym] = counts.get(sym, 0) + n * segment_coeff
        if sum(counts.values()) > MAX_ATOMS:
            parser.error(f"total atoms exceeds cap {MAX_ATOMS}")
        if parser.peek() in _HYDRATE_SEPS:
            parser.i += 1
            segment_coeff = parser.number() or 1
            if not parser.peek():
                parser.error("hydrate separator with nothing after it")
            continue
        break
    if parser.i != len(body):
        parser.error(f"unexpected {body[parser.i:]!r}")
    composition = {s: _clean_count(counts[s]) for s in _hill_order(counts)}
    return {"formula": formula, "composition": composition,
            "charge": charge, "coefficient": _clean_count(coefficient),
            "total_atoms": _clean_count(sum(counts.values())),
            "empirical_formula": _formula_string(
                *_empirical_parts(counts, charge)),
            "hill_formula": _formula_string(counts, charge)}


def _hill_order(counts):
    """Hill order: C, then H, then alphabetical (alphabetical w/o C)."""
    rest = sorted(s for s in counts if s not in ("C", "H"))
    head = [s for s in ("C", "H") if s in counts] if "C" in counts else []
    if "C" not in counts:
        rest = sorted(counts)
    return head + rest


def _charge_suffix(charge):
    if not charge:
        return ""
    mag = "" if abs(charge) == 1 else str(abs(charge))
    return "^" + mag + ("+" if charge > 0 else "-")


def _formula_string(counts, charge=0):
    parts = []
    for sym in _hill_order(counts):
        n = counts[sym]
        parts.append(sym if n == 1 else f"{sym}{_clean_count(n)}")
    return "".join(parts) + _charge_suffix(charge)


def _empirical_counts(counts):
    fracs = {s: Fraction(n).limit_denominator(1000)
             if not float(n).is_integer() else Fraction(int(n))
             for s, n in counts.items()}
    for s, n in counts.items():
        if abs(float(fracs[s]) - n) > 1e-9 * max(1.0, abs(n)):
            return dict(counts)      # not a simple ratio; leave as-is
    scale = 1
    for f in fracs.values():
        scale = scale * f.denominator // math.gcd(scale, f.denominator)
    ints = {s: int(f * scale) for s, f in fracs.items()}
    divisor = 0
    for n in ints.values():
        divisor = math.gcd(divisor, n)
    if divisor > 1:
        ints = {s: n // divisor for s, n in ints.items()}
    return ints


def _empirical_parts(counts, charge):
    """Empirical counts + charge per empirical unit. If reducing the
    counts would make the charge fractional (H2^+ -> H^+0.5), the
    formula is already empirical as written."""
    empirical = _empirical_counts(counts)
    if not charge:
        return empirical, 0
    factor = Fraction(sum(empirical.values())).limit_denominator(1000) \
        / Fraction(sum(counts.values())).limit_denominator(1000)
    scaled = charge * factor
    if scaled.denominator != 1:
        return dict(counts), charge
    return empirical, int(scaled)


def _molar_mass_of(composition):
    return sum(_ELEMENTS[s]["atomic_weight"] * n
               for s, n in composition.items())


def _composition_detail(composition):
    total = _molar_mass_of(composition)
    detail = {}
    for sym, n in composition.items():
        contribution = _ELEMENTS[sym]["atomic_weight"] * n
        detail[sym] = {
            "count": _clean_count(n),
            "atomic_weight": _ELEMENTS[sym]["atomic_weight"],
            "mass_contribution_g_per_mol": contribution,
            "mass_fraction": contribution / total,
            "mass_percent": 100.0 * contribution / total,
        }
    return total, detail


def _formula_arg(kw, name="formula"):
    return parse_formula(_str_param(kw, name))


# ------------------------------------------------------------------ species
def _species_list(kw, name, required=True):
    raw = kw.get(name)
    if raw is None:
        if required:
            raise StatsError(f"missing required parameter: {name}")
        return []
    if not isinstance(raw, list) or not raw or len(raw) > MAX_SPECIES:
        raise StatsError(f"{name} must be a list of 1..{MAX_SPECIES} "
                         "species")
    out = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            item = {"formula": item}
        if not isinstance(item, dict):
            raise StatsError(f"{name}[{i}] must be a species dict or "
                             "formula string")
        _only(item, ("formula", "coefficient", "moles", "mass_g",
                     "concentration_mol_per_l",
                     "initial_concentration_mol_per_l"))
        parsed = parse_formula(_str_param(item, "formula"))
        if parsed["coefficient"] != 1:
            raise StatsError(f"{name}[{i}]: put the coefficient in "
                             "'coefficient', not in the formula")
        coeff = _pos(num(item.get("coefficient", 1),
                         f"{name}[{i}].coefficient"), "coefficient")
        entry = {"formula": item["formula"], "coefficient": coeff,
                 "composition": parsed["composition"],
                 "charge": parsed["charge"],
                 "molar_mass_g_per_mol":
                     _molar_mass_of(parsed["composition"])}
        for key in ("moles", "mass_g", "concentration_mol_per_l",
                    "initial_concentration_mol_per_l"):
            if item.get(key) is not None:
                entry[key] = num(item[key], f"{name}[{i}].{key}")
        out.append(entry)
    return out


def _species_moles(entry, name):
    moles, mass = entry.get("moles"), entry.get("mass_g")
    if (moles is None) == (mass is None):
        raise StatsError(f"{name} ({entry['formula']}): give exactly one "
                         "of moles, mass_g")
    if moles is not None:
        return _nonneg(moles, "moles")
    return _nonneg(mass, "mass_g") / entry["molar_mass_g_per_mol"]


def _reject_species_fields(species, fields, context):
    for sp in species:
        bad = [f for f in fields if sp.get(f) is not None]
        if bad:
            raise StatsError(f"{context} ({sp['formula']}): "
                             f"{', '.join(bad)} not used here")


def _balance_diff(reactants, products):
    diff, charge_diff = {}, 0.0
    for sign, species in ((-1, reactants), (1, products)):
        for sp in species:
            for sym, n in sp["composition"].items():
                diff[sym] = diff.get(sym, 0.0) + sign * sp["coefficient"] * n
            charge_diff += sign * sp["coefficient"] * sp["charge"]
    diff = {s: _clean_count(v) for s, v in sorted(diff.items())
            if abs(v) > 1e-9}
    return diff, _clean_count(charge_diff)


def _require_balanced(reactants, products):
    diff, charge_diff = _balance_diff(reactants, products)
    if diff or charge_diff:
        raise StatsError(
            f"reaction is not balanced: product-minus-reactant atom "
            f"diff {diff}, charge diff {charge_diff} (use "
            "balance_equation, or pass check_balance=false)")


def _check_balance_flag(kw):
    flag = kw.get("check_balance", True)
    if not isinstance(flag, bool):
        raise StatsError("check_balance must be a boolean")
    return flag


# ---------------------------------------------------------------------- ops
def _op_constants(kw, digits, rounding):
    _only(kw, ("name",))
    name = kw.get("name")
    if name is None:
        table = {k: {"value": v, "unit": u}
                 for k, (v, u) in _CONSTANTS.items()}
        formatted = ", ".join(f"{k}={fmt(v, digits, rounding)} {u}"
                              for k, (v, u) in _CONSTANTS.items())
        return _finish("constants", table, "", digits, rounding,
                       {"element_data_version": ELEMENT_DATA_VERSION,
                        "element_data_source": ELEMENT_DATA_SOURCE},
                       formatted)
    if not isinstance(name, str) or name not in _CONSTANTS:
        raise StatsError(f"unknown constant {name!r}; one of "
                         f"{sorted(_CONSTANTS)}")
    value, unit = _CONSTANTS[name]
    return _finish("constants", value, unit, digits, rounding,
                   {"name": name})


def _element_out(op, rec, digits, rounding):
    note = "" if rec["standard_atomic_weight"] else \
        " (no standard atomic weight; bracketed mass number)"
    return _finish(op, dict(rec), "g/mol", digits, rounding,
                   {"atomic_number": rec["atomic_number"],
                    "symbol": rec["symbol"], "name": rec["name"],
                    "atomic_weight": rec["atomic_weight"],
                    "standard_atomic_weight":
                        rec["standard_atomic_weight"],
                    "element_data_version": ELEMENT_DATA_VERSION},
                   f"{rec['symbol']} ({rec['name']}, Z="
                   f"{rec['atomic_number']}): "
                   f"{fmt(rec['atomic_weight'], digits, rounding)} "
                   f"g/mol{note}")


def _op_element(kw, digits, rounding):
    _only(kw, ("symbol", "name", "atomic_number"))
    given = [k for k in ("symbol", "name", "atomic_number")
             if kw.get(k) is not None]
    if len(given) != 1:
        raise StatsError("element needs exactly one of symbol, name, "
                         "atomic_number")
    if given == ["symbol"]:
        symbol = _str_param(kw, "symbol")
        rec = _ELEMENTS.get(symbol)
        if rec is None:
            raise StatsError(f"unknown element symbol {symbol!r} "
                             "(symbols are case-sensitive)")
    elif given == ["name"]:
        rec = _ELEMENTS_BY_NAME.get(_str_param(kw, "name").lower())
        if rec is None:
            raise StatsError(f"unknown element name {kw['name']!r}")
    else:
        z = _int_param(kw, "atomic_number", lo=1, hi=118)
        rec = _ELEMENTS_BY_Z[z]
    return _element_out("element", rec, digits, rounding)


def _op_elements(kw, digits, rounding):
    _only(kw, ("query",))
    query = kw.get("query")
    records = [_ELEMENTS_BY_Z[z] for z in range(1, 119)]
    if query is not None:
        if not isinstance(query, str) or not query.strip():
            raise StatsError("query must be a non-empty string")
        q = query.strip().lower()
        records = [r for r in records
                   if q in r["name"].lower() or q == r["symbol"].lower()]
    result = [dict(r) for r in records]
    formatted = "; ".join(
        f"{r['symbol']} {fmt(r['atomic_weight'], digits, rounding)}"
        for r in records) or "no matching elements"
    return _finish("elements", result, "g/mol", digits, rounding,
                   {"count": len(records),
                    "element_data_version": ELEMENT_DATA_VERSION,
                    "element_data_source": ELEMENT_DATA_SOURCE},
                   formatted)


def _op_parse_formula(kw, digits, rounding):
    _only(kw, ("formula",))
    parsed = _formula_arg(kw)
    comp = ", ".join(f"{s}:{n}" for s, n in parsed["composition"].items())
    formatted = (f"{parsed['formula']}: {comp}; charge "
                 f"{parsed['charge']:+d}; empirical "
                 f"{parsed['empirical_formula']}")
    return _finish("parse_formula", dict(parsed), "", digits, rounding,
                   dict(parsed), formatted)


def _molar_mass_out(op, kw, digits, rounding):
    _only(kw, ("formula",))
    parsed = _formula_arg(kw)
    total, detail = _composition_detail(parsed["composition"])
    nonstandard = [s for s in parsed["composition"]
                   if not _ELEMENTS[s]["standard_atomic_weight"]]
    extra = {"formula": parsed["formula"],
             "composition": parsed["composition"],
             "composition_detail": detail,
             "charge": parsed["charge"],
             "coefficient": parsed["coefficient"],
             "total_atoms": parsed["total_atoms"],
             "empirical_formula": parsed["empirical_formula"],
             "hill_formula": parsed["hill_formula"],
             "element_data_version": ELEMENT_DATA_VERSION}
    if nonstandard:
        extra["elements_without_standard_atomic_weight"] = nonstandard
        extra["note"] = ("uses bracketed mass numbers for "
                         + ", ".join(nonstandard)
                         + "; molar mass is approximate")
    if parsed["coefficient"] != 1:
        extra["note"] = (extra.get("note", "") + " leading coefficient "
                         "included in the composition").strip()
    percents = ", ".join(
        f"{s} {fmt(d['mass_percent'], digits, rounding)}%"
        for s, d in detail.items())
    formatted = (f"{parsed['formula']}: {fmt(total, digits, rounding)} "
                 f"g/mol ({percents})")
    return _finish(op, total, "g/mol", digits, rounding, extra, formatted)


def _op_mass_percent(kw, digits, rounding):
    _only(kw, ("formula", "element"))
    parsed = _formula_arg(kw)
    symbol = _str_param(kw, "element")
    if symbol not in _ELEMENTS:
        raise StatsError(f"unknown element symbol {symbol!r}")
    _total, detail = _composition_detail(parsed["composition"])
    percent = detail.get(symbol, {}).get("mass_percent", 0.0)
    return _finish("mass_percent", percent, "%", digits, rounding,
                   {"formula": parsed["formula"], "element": symbol,
                    "mass_fraction": percent / 100.0,
                    "element_data_version": ELEMENT_DATA_VERSION},
                   f"{symbol} in {parsed['formula']}: "
                   f"{fmt(percent, digits, rounding)}% by mass")


def _counts_dict(raw, name, positive=True):
    if not isinstance(raw, dict) or not raw or len(raw) > MAX_SPECIES:
        raise StatsError(f"{name} must be a dict of 1..{MAX_SPECIES} "
                         "element entries")
    counts = {}
    for symbol, value in raw.items():
        if symbol not in _ELEMENTS:
            raise StatsError(f"unknown element symbol {symbol!r} in {name}")
        v = num(value, f"{name}[{symbol}]")
        counts[symbol] = _pos(v, f"{name}[{symbol}]") if positive else v
    return counts


def _op_empirical_formula(kw, digits, rounding):
    _only(kw, ("formula", "composition"))
    if (kw.get("formula") is None) == (kw.get("composition") is None):
        raise StatsError("empirical_formula needs exactly one of "
                         "formula, composition")
    if kw.get("formula") is not None:
        parsed = _formula_arg(kw)
        counts, charge = parsed["composition"], parsed["charge"]
    else:
        counts, charge = _counts_dict(kw["composition"],
                                      "composition"), 0
    empirical, charge = _empirical_parts(counts, charge)
    text = _formula_string(empirical, charge)
    return _finish("empirical_formula", text, "", digits, rounding,
                   {"empirical_composition":
                        {s: _clean_count(empirical[s])
                         for s in _hill_order(empirical)},
                    "charge": charge},
                   f"empirical formula: {text}")


def _op_empirical_from_percent(kw, digits, rounding):
    _only(kw, ("composition_percent",))
    percents = _counts_dict(kw.get("composition_percent"),
                            "composition_percent")
    total_percent = sum(percents.values())
    if abs(total_percent - 100.0) > 2.0:
        raise StatsError(f"composition_percent sums to {total_percent}, "
                         "not ~100")
    moles = {s: p / _ELEMENTS[s]["atomic_weight"]
             for s, p in percents.items()}
    smallest = min(moles.values())
    ratios = {s: m / smallest for s, m in moles.items()}
    best = None
    for mult in range(1, 101):
        rounded = {s: round(r * mult) for s, r in ratios.items()}
        if min(rounded.values()) < 1:
            continue
        error = max(abs(r * mult - rounded[s])
                    for s, r in ratios.items())
        if best is None or error < best[0]:
            best = (error, rounded)
        if error <= 0.05:
            break
    if best is None or best[0] > 0.1:
        raise StatsError("percent composition does not reduce to a "
                         "simple whole-number ratio")
    empirical = _empirical_counts(best[1])
    text = _formula_string(empirical)
    return _finish("empirical_from_percent", text, "", digits, rounding,
                   {"empirical_composition":
                        {s: empirical[s] for s in _hill_order(empirical)},
                    "mole_ratios": ratios,
                    "element_data_version": ELEMENT_DATA_VERSION},
                   f"empirical formula: {text}")


def _op_molecular_formula(kw, digits, rounding):
    _only(kw, ("empirical_formula", "molar_mass_g_per_mol", "tolerance"))
    parsed = parse_formula(_str_param(kw, "empirical_formula"))
    if parsed["coefficient"] != 1:
        raise StatsError("empirical_formula must not carry a coefficient")
    target = _pos(_get(kw, "molar_mass_g_per_mol", required=True),
                  "molar_mass_g_per_mol")
    tolerance = _pos(_get(kw, "tolerance", default=0.02), "tolerance")
    unit_mass = _molar_mass_of(parsed["composition"])
    multiplier = round(target / unit_mass)
    if multiplier < 1 or abs(multiplier * unit_mass - target) \
            > tolerance * target:
        raise StatsError(f"molar mass {target} g/mol is not a whole "
                         f"multiple of the empirical unit mass "
                         f"{unit_mass} g/mol (within tolerance "
                         f"{tolerance})")
    counts = {s: n * multiplier
              for s, n in parsed["composition"].items()}
    text = _formula_string(counts, parsed["charge"] * multiplier)
    return _finish("molecular_formula", text, "", digits, rounding,
                   {"multiplier": multiplier,
                    "empirical_unit_mass_g_per_mol": unit_mass,
                    "molar_mass_g_per_mol": multiplier * unit_mass,
                    "composition": {s: _clean_count(counts[s])
                                    for s in _hill_order(counts)},
                    "element_data_version": ELEMENT_DATA_VERSION},
                   f"molecular formula: {text} "
                   f"({fmt(multiplier * unit_mass, digits, rounding)} "
                   "g/mol)")


def _molar_mass_param(kw):
    """Molar mass from formula xor molar_mass_g_per_mol, or None."""
    if kw.get("formula") is not None \
            and kw.get("molar_mass_g_per_mol") is not None:
        raise StatsError("give only one of formula, "
                         "molar_mass_g_per_mol")
    if kw.get("formula") is not None:
        parsed = _formula_arg(kw)
        if parsed["coefficient"] != 1:
            raise StatsError("formula must not carry a leading "
                             "coefficient here")
        return _molar_mass_of(parsed["composition"]), parsed["formula"]
    if kw.get("molar_mass_g_per_mol") is not None:
        return _pos(num(kw["molar_mass_g_per_mol"],
                        "molar_mass_g_per_mol"),
                    "molar_mass_g_per_mol"), None
    return None, None


def _op_amount(kw, digits, rounding):
    _only(kw, ("mass_g", "moles", "particles", "formula",
               "molar_mass_g_per_mol"))
    molar_mass, formula = _molar_mass_param(kw)
    mass = _get(kw, "mass_g")
    moles = _get(kw, "moles")
    particles = _get(kw, "particles")
    if mass is not None:
        _nonneg(mass, "mass_g")
        if molar_mass is None:
            raise StatsError("mass_g needs formula or "
                             "molar_mass_g_per_mol")
    if moles is not None:
        _nonneg(moles, "moles")
    if particles is not None:
        _nonneg(particles, "particles")
    derived = []
    if moles is None and mass is not None:
        moles = mass / molar_mass
        derived.append("moles")
    if moles is None and particles is not None:
        moles = particles / AVOGADRO
        derived.append("moles")
    if moles is None:
        raise StatsError("amount needs at least one of mass_g, moles, "
                         "particles")
    if mass is None and molar_mass is not None:
        mass = moles * molar_mass
        derived.append("mass_g")
    elif mass is not None:
        _close(moles * molar_mass, mass, "mass_g")
    if particles is None:
        particles = moles * AVOGADRO
        derived.append("particles")
    else:
        _close(moles * AVOGADRO, particles, "particles")
    fields = {"moles": (moles, "mol"), "particles": (particles, "")}
    if mass is not None:
        fields = {"mass_g": (mass, "g"), **fields}
    extra = {"derived": derived}
    if formula is not None:
        extra["formula"] = formula
    if molar_mass is not None:
        extra["molar_mass_g_per_mol"] = molar_mass
    primary = "mass_g" if "mass_g" in derived else "moles"
    if "mass_g" not in fields:
        primary = "moles"
    return _multi("amount", fields, digits, rounding, primary, extra)


def _limiting(kw):
    reactants = _species_list(kw, "reactants")
    products = _species_list(kw, "products", required=False)
    _reject_species_fields(reactants, ("concentration_mol_per_l",
                                       "initial_concentration_mol_per_l"),
                           "reactants")
    _reject_species_fields(products, ("moles", "mass_g",
                                      "concentration_mol_per_l",
                                      "initial_concentration_mol_per_l"),
                           "products")
    if products and _check_balance_flag(kw):
        _require_balanced(reactants, products)
    rows = []
    for sp in reactants:
        moles = _species_moles(sp, "reactants")
        rows.append({**sp, "moles_initial": moles,
                     "extent_mol": moles / sp["coefficient"]})
    extent = min(r["extent_mol"] for r in rows)
    limiting = [r["formula"] for r in rows
                if abs(r["extent_mol"] - extent)
                <= 1e-12 * max(1.0, extent)]
    return reactants, products, rows, extent, limiting


def _op_limiting_reagent(kw, digits, rounding):
    _only(kw, ("reactants", "products", "check_balance"))
    _r, products, rows, extent, limiting = _limiting(kw)
    reactant_rows = [{
        "formula": r["formula"], "coefficient": r["coefficient"],
        "moles_initial": r["moles_initial"],
        "mass_initial_g": r["moles_initial"]
        * r["molar_mass_g_per_mol"],
        "moles_consumed": extent * r["coefficient"],
        "moles_remaining": max(0.0, r["moles_initial"]
                               - extent * r["coefficient"]),
        "mass_remaining_g": max(0.0, r["moles_initial"]
                                - extent * r["coefficient"])
        * r["molar_mass_g_per_mol"],
        "limiting": r["formula"] in limiting,
    } for r in rows]
    product_rows = [{
        "formula": p["formula"], "coefficient": p["coefficient"],
        "theoretical_moles": extent * p["coefficient"],
        "theoretical_mass_g": extent * p["coefficient"]
        * p["molar_mass_g_per_mol"],
    } for p in products]
    extra = {"limiting_reagents": limiting, "reactants": reactant_rows,
             "products": product_rows, "extent_mol": extent}
    formatted = (f"limiting reagent: {', '.join(limiting)}; extent "
                 f"{fmt(extent, digits, rounding)} mol")
    if product_rows:
        formatted += "; theoretical yield " + ", ".join(
            f"{p['formula']} "
            f"{fmt(p['theoretical_mass_g'], digits, rounding)} g"
            for p in product_rows)
    return _finish("limiting_reagent", limiting, "", digits, rounding,
                   extra, formatted)


def _op_percent_yield(kw, digits, rounding):
    _only(kw, ("theoretical_mass_g", "actual_mass_g", "theoretical_moles",
               "actual_moles", "reactants", "products", "check_balance",
               "actual_product_formula", "actual_product_mass_g",
               "actual_product_moles"))
    pairs = [("theoretical_mass_g", "actual_mass_g", "g"),
             ("theoretical_moles", "actual_moles", "mol")]
    given = [(t, a, u) for t, a, u in pairs
             if kw.get(t) is not None or kw.get(a) is not None]
    if given and kw.get("reactants") is not None:
        raise StatsError("give either theoretical/actual amounts or "
                         "reactants+products, not both")
    if given:
        if len(given) > 1:
            raise StatsError("give theoretical/actual in one unit only "
                             "(mass_g or moles)")
        t_name, a_name, unit = given[0]
        theoretical = _pos(_get(kw, t_name, required=True), t_name)
        actual = _nonneg(_get(kw, a_name, required=True), a_name)
        extra = {"theoretical": theoretical, "actual": actual,
                 "unit_of_amounts": unit}
    elif kw.get("reactants") is not None:
        _r, products, _rows, extent, limiting = _limiting(kw)
        if not products:
            raise StatsError("percent_yield from reactants needs "
                             "products")
        formula = kw.get("actual_product_formula")
        if formula is None:
            if len(products) != 1:
                raise StatsError("actual_product_formula is required "
                                 "with multiple products")
            product = products[0]
        else:
            matches = [p for p in products if p["formula"] == formula]
            if len(matches) != 1:
                raise StatsError(f"actual_product_formula {formula!r} "
                                 "does not match exactly one product")
            product = matches[0]
        theoretical_moles = extent * product["coefficient"]
        if (kw.get("actual_product_mass_g") is None) == \
                (kw.get("actual_product_moles") is None):
            raise StatsError("give exactly one of "
                             "actual_product_mass_g, "
                             "actual_product_moles")
        if kw.get("actual_product_moles") is not None:
            actual = _nonneg(num(kw["actual_product_moles"],
                                 "actual_product_moles"),
                             "actual_product_moles")
            theoretical, unit = theoretical_moles, "mol"
        else:
            actual = _nonneg(num(kw["actual_product_mass_g"],
                                 "actual_product_mass_g"),
                             "actual_product_mass_g")
            theoretical = theoretical_moles \
                * product["molar_mass_g_per_mol"]
            unit = "g"
        _pos(theoretical, "theoretical yield")
        extra = {"theoretical": theoretical, "actual": actual,
                 "unit_of_amounts": unit,
                 "product_formula": product["formula"],
                 "limiting_reagents": limiting}
    else:
        raise StatsError("percent_yield needs theoretical/actual "
                         "amounts or reactants+products+actual product")
    percent = 100.0 * actual / theoretical
    if percent > 100.0:
        extra["note"] = ("yield above 100% indicates impure product or "
                         "measurement error")
    return _finish("percent_yield", percent, "%", digits, rounding,
                   extra,
                   f"percent yield = {fmt(percent, digits, rounding)}% "
                   f"({fmt(actual, digits, rounding)} {unit} of "
                   f"{fmt(theoretical, digits, rounding)} {unit})")


def _op_stoichiometric_conversion(kw, digits, rounding):
    _only(kw, ("source", "target"))
    for name in ("source", "target"):
        if not isinstance(kw.get(name), dict):
            raise StatsError(f"{name} must be a species dict")
    source = _species_list({"x": [kw["source"]]}, "x")[0]
    target = _species_list({"x": [kw["target"]]}, "x")[0]
    _reject_species_fields([source, target],
                           ("concentration_mol_per_l",
                            "initial_concentration_mol_per_l"), "species")
    if target.get("moles") is not None or target.get("mass_g") is not None:
        raise StatsError("target must not carry an amount; it is solved")
    source_moles = _species_moles(source, "source")
    target_moles = source_moles * target["coefficient"] \
        / source["coefficient"]
    fields = {"target_moles": (target_moles, "mol"),
              "target_mass_g": (target_moles
                                * target["molar_mass_g_per_mol"], "g"),
              "source_moles": (source_moles, "mol")}
    extra = {"source_formula": source["formula"],
             "target_formula": target["formula"]}
    return _multi("stoichiometric_conversion", fields, digits, rounding,
                  "target_moles", extra)


def _op_balance_check(kw, digits, rounding):
    _only(kw, ("reactants", "products"))
    reactants = _species_list(kw, "reactants")
    products = _species_list(kw, "products")
    for group in (reactants, products):
        _reject_species_fields(group, ("moles", "mass_g",
                                       "concentration_mol_per_l",
                                       "initial_concentration_mol_per_l"),
                               "species")
    diff, charge_diff = _balance_diff(reactants, products)
    balanced = not diff and not charge_diff
    return _finish("balance_check", balanced, "", digits, rounding,
                   {"balanced": balanced,
                    "atom_diff_products_minus_reactants": diff,
                    "charge_diff_products_minus_reactants": charge_diff},
                   "balanced" if balanced else
                   f"not balanced: atom diff {diff}, "
                   f"charge diff {charge_diff}")


def _nullspace(matrix, n_cols):
    """RREF over Fractions; returns basis vectors of {x : M x = 0}."""
    rows = [row[:] for row in matrix]
    pivots, r = [], 0
    for c in range(n_cols):
        pivot = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        scale = rows[r][c]
        rows[r] = [v / scale for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                factor = rows[i][c]
                rows[i] = [v - factor * w
                           for v, w in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
        if r == len(rows):
            break
    basis = []
    for free in (c for c in range(n_cols) if c not in pivots):
        vec = [Fraction(0)] * n_cols
        vec[free] = Fraction(1)
        for row, col in zip(rows, pivots):
            vec[col] = -row[free]
        basis.append(vec)
    return basis


def _op_balance_equation(kw, digits, rounding):
    _only(kw, ("reactants", "products"))
    reactants = _species_list(kw, "reactants")
    products = _species_list(kw, "products")
    for group in (reactants, products):
        _reject_species_fields(group, ("moles", "mass_g",
                                       "concentration_mol_per_l",
                                       "initial_concentration_mol_per_l"),
                               "species")
        for sp in group:
            if sp["coefficient"] != 1:
                raise StatsError("balance_equation solves coefficients; "
                                 "do not supply them")
    species = reactants + products
    elements = sorted({s for sp in species for s in sp["composition"]})
    matrix = []
    for element in elements:
        matrix.append([Fraction(sp["composition"].get(element, 0))
                       .limit_denominator(1000)
                       * (1 if i < len(reactants) else -1)
                       for i, sp in enumerate(species)])
    if any(sp["charge"] for sp in species):
        matrix.append([Fraction(sp["charge"])
                       * (1 if i < len(reactants) else -1)
                       for i, sp in enumerate(species)])
    basis = _nullspace(matrix, len(species))
    if not basis:
        raise StatsError("no nonzero coefficients balance this "
                         "reaction")
    if len(basis) > 1:
        raise StatsError("balancing is underdetermined (more than one "
                         "independent solution); split the reaction")
    vec = basis[0]
    if all(v < 0 for v in vec):
        vec = [-v for v in vec]
    if any(v <= 0 for v in vec):
        raise StatsError("no all-positive coefficients balance this "
                         "reaction (a species is on the wrong side or "
                         "does not participate)")
    scale = 1
    for v in vec:
        scale = scale * v.denominator // math.gcd(scale, v.denominator)
    coeffs = [int(v * scale) for v in vec]
    divisor = 0
    for c in coeffs:
        divisor = math.gcd(divisor, c)
    coeffs = [c // divisor for c in coeffs]

    def side(group, group_coeffs):
        return [{"formula": sp["formula"], "coefficient": c}
                for sp, c in zip(group, group_coeffs)]

    def render(group, group_coeffs):
        return " + ".join(sp["formula"] if c == 1 else f"{c}{sp['formula']}"
                          for sp, c in zip(group, group_coeffs))

    equation = (render(reactants, coeffs[:len(reactants)]) + " -> "
                + render(products, coeffs[len(reactants):]))
    return _finish("balance_equation", equation, "", digits, rounding,
                   {"reactants": side(reactants, coeffs[:len(reactants)]),
                    "products": side(products, coeffs[len(reactants):]),
                    "coefficients": coeffs},
                   equation)


def _op_molarity(kw, digits, rounding):
    _only(kw, ("moles", "mass_g", "formula", "molar_mass_g_per_mol",
               "molarity_mol_per_l", "volume_l"))
    molar_mass, formula = _molar_mass_param(kw)
    moles, mass = _get(kw, "moles"), _get(kw, "mass_g")
    molarity, volume = _get(kw, "molarity_mol_per_l"), _get(kw, "volume_l")
    for value, name in ((moles, "moles"), (mass, "mass_g"),
                        (molarity, "molarity_mol_per_l")):
        if value is not None:
            _nonneg(value, name)
    if volume is not None:
        _pos(volume, "volume_l")
    if mass is not None:
        if molar_mass is None:
            raise StatsError("mass_g needs formula or "
                             "molar_mass_g_per_mol")
        mass_moles = mass / molar_mass
        if moles is None:
            moles = mass_moles
        else:
            _close(mass_moles, moles, "moles")
    if moles is None and molarity is not None and volume is not None:
        moles = molarity * volume
    if molarity is None and moles is not None and volume is not None:
        molarity = moles / volume
    if volume is None and moles is not None and molarity:
        volume = moles / molarity
    if molarity is None or volume is None or moles is None:
        raise StatsError("molarity needs enough of moles/mass_g, "
                         "molarity_mol_per_l, volume_l to determine "
                         "the rest (two of the three)")
    _close(molarity * volume, moles, "moles")
    fields = {"molarity_mol_per_l": (molarity, "mol/L"),
              "moles": (moles, "mol"), "volume_l": (volume, "L")}
    extra = {}
    if molar_mass is not None:
        fields["mass_g"] = (moles * molar_mass, "g")
        extra["molar_mass_g_per_mol"] = molar_mass
    if formula is not None:
        extra["formula"] = formula
    return _multi("molarity", fields, digits, rounding,
                  "molarity_mol_per_l", extra)


def _op_dilution(kw, digits, rounding):
    _only(kw, ("initial_concentration_mol_per_l", "c1",
               "initial_volume_l", "v1_l",
               "final_concentration_mol_per_l", "c2",
               "final_volume_l", "v2_l"))
    c1 = _get(kw, "initial_concentration_mol_per_l", "c1")
    v1 = _get(kw, "initial_volume_l", "v1_l")
    c2 = _get(kw, "final_concentration_mol_per_l", "c2")
    v2 = _get(kw, "final_volume_l", "v2_l")
    values = {"c1": c1, "v1_l": v1, "c2": c2, "v2_l": v2}
    for name, value in values.items():
        if value is not None:
            _pos(value, name)
    given = [n for n, v in values.items() if v is not None]
    if len(given) < 3:
        raise StatsError("dilution needs at least 3 of c1, v1_l, c2, "
                         "v2_l (C1V1 = C2V2)")
    if c1 is None:
        c1 = c2 * v2 / v1
    elif v1 is None:
        v1 = c2 * v2 / c1
    elif c2 is None:
        c2 = c1 * v1 / v2
    elif v2 is None:
        v2 = c1 * v1 / c2
    _close(c1 * v1, c2 * v2, "c2*v2_l")
    fields = {"initial_concentration_mol_per_l": (c1, "mol/L"),
              "initial_volume_l": (v1, "L"),
              "final_concentration_mol_per_l": (c2, "mol/L"),
              "final_volume_l": (v2, "L"),
              "moles_solute": (c1 * v1, "mol")}
    extra = {"solved_for": [n for n in values if n not in given]}
    if c2 > c1:
        extra["note"] = "final concentration exceeds initial; not a " \
                        "dilution"
    return _multi("dilution", fields, digits, rounding,
                  "final_concentration_mol_per_l", extra)


def _op_molality(kw, digits, rounding):
    _only(kw, ("moles", "mass_g", "formula", "molar_mass_g_per_mol",
               "solvent_mass_kg"))
    molar_mass, formula = _molar_mass_param(kw)
    moles, mass = _get(kw, "moles"), _get(kw, "mass_g")
    solvent = _pos(_get(kw, "solvent_mass_kg", required=True),
                   "solvent_mass_kg")
    if (moles is None) == (mass is None):
        raise StatsError("molality needs exactly one of moles, mass_g")
    if mass is not None:
        if molar_mass is None:
            raise StatsError("mass_g needs formula or "
                             "molar_mass_g_per_mol")
        moles = _nonneg(mass, "mass_g") / molar_mass
    else:
        _nonneg(moles, "moles")
    fields = {"molality_mol_per_kg": (moles / solvent, "mol/kg"),
              "moles": (moles, "mol"),
              "solvent_mass_kg": (solvent, "kg")}
    extra = {"formula": formula} if formula else None
    return _multi("molality", fields, digits, rounding,
                  "molality_mol_per_kg", extra)


def _ph_fields(h, kw_value):
    oh = kw_value / h
    return {"ph": (-math.log10(h), ""),
            "poh": (-math.log10(oh), ""),
            "h_concentration_mol_per_l": (h, "mol/L"),
            "oh_concentration_mol_per_l": (oh, "mol/L")}


def _ph_out(op, h, kw_value, digits, rounding, extra=None):
    fields = _ph_fields(h, kw_value)
    body = {"ion_product_kw": kw_value}
    if extra:
        body.update(extra)
    return _multi(op, fields, digits, rounding, "ph", body)


def _op_ph(kw, digits, rounding):
    _only(kw, ("ph", "poh", "h_concentration_mol_per_l",
               "oh_concentration_mol_per_l", "ion_product_kw"))
    kw_value = _kw_value(kw)
    names = ("ph", "poh", "h_concentration_mol_per_l",
             "oh_concentration_mol_per_l")
    given = [n for n in names if kw.get(n) is not None]
    if len(given) != 1:
        raise StatsError(f"ph needs exactly one of {', '.join(names)}")
    name, value = given[0], num(kw[given[0]], given[0])
    if name == "ph":
        h = 10.0 ** (-value)
    elif name == "poh":
        h = kw_value / 10.0 ** (-value)
    elif name == "h_concentration_mol_per_l":
        h = _pos(value, name)
    else:
        h = kw_value / _pos(value, name)
    if not math.isfinite(h) or h <= 0:
        raise StatsError("resulting [H+] is not finite")
    return _ph_out("ph", h, kw_value, digits, rounding)


def _strong_h(equivalents_conc, kw_value):
    """[H+] for strong acid at equivalents concentration, water
    autoionisation included (exact charge balance)."""
    return (equivalents_conc
            + math.sqrt(equivalents_conc ** 2 + 4 * kw_value)) / 2


def _op_strong_acid_ph(kw, digits, rounding):
    _only(kw, ("concentration_mol_per_l", "protons", "ion_product_kw"))
    conc = _nonneg(_get(kw, "concentration_mol_per_l", required=True),
                   "concentration_mol_per_l")
    protons = _int_param(kw, "protons", default=1, hi=10)
    kw_value = _kw_value(kw)
    return _ph_out("strong_acid_ph", _strong_h(conc * protons, kw_value),
                   kw_value, digits, rounding,
                   {"concentration_mol_per_l": conc, "protons": protons,
                    "note": "complete dissociation assumed"})


def _op_strong_base_ph(kw, digits, rounding):
    _only(kw, ("concentration_mol_per_l", "hydroxides", "ion_product_kw"))
    conc = _nonneg(_get(kw, "concentration_mol_per_l", required=True),
                   "concentration_mol_per_l")
    hydroxides = _int_param(kw, "hydroxides", default=1, hi=10)
    kw_value = _kw_value(kw)
    oh = _strong_h(conc * hydroxides, kw_value)
    return _ph_out("strong_base_ph", kw_value / oh, kw_value, digits,
                   rounding,
                   {"concentration_mol_per_l": conc,
                    "hydroxides": hydroxides,
                    "note": "complete dissociation assumed"})


def _constant_pair(kw, k_name, pk_name):
    if (kw.get(k_name) is None) == (kw.get(pk_name) is None):
        raise StatsError(f"give exactly one of {k_name}, {pk_name}")
    if kw.get(k_name) is not None:
        k = _pos(num(kw[k_name], k_name), k_name)
        return k, -math.log10(k)
    pk = num(kw[pk_name], pk_name)
    return 10.0 ** (-pk), pk


def _weak_ion(conc, k, kw_value):
    """Solve x = Kw/x + C*K/(K+x) for x = [H+] (weak acid) or [OH-]
    (weak base), water autoionisation included, by bisection."""
    def f(x):
        return x - kw_value / x - conc * k / (k + x)
    lo, hi = 1e-18, max(1.0, conc + 1.0, math.sqrt(kw_value) * 2)
    for _ in range(200):
        mid = math.sqrt(lo * hi)      # geometric: spans many decades
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def _op_weak_acid_ph(kw, digits, rounding):
    _only(kw, ("concentration_mol_per_l", "ka", "pka", "ion_product_kw"))
    conc = _nonneg(_get(kw, "concentration_mol_per_l", required=True),
                   "concentration_mol_per_l")
    ka, pka = _constant_pair(kw, "ka", "pka")
    kw_value = _kw_value(kw)
    h = _weak_ion(conc, ka, kw_value)
    return _ph_out("weak_acid_ph", h, kw_value, digits, rounding,
                   {"concentration_mol_per_l": conc, "ka": ka,
                    "pka": pka,
                    "percent_dissociation":
                        100.0 * ka / (ka + h) if conc else 0.0})


def _op_weak_base_ph(kw, digits, rounding):
    _only(kw, ("concentration_mol_per_l", "kb", "pkb", "ion_product_kw"))
    conc = _nonneg(_get(kw, "concentration_mol_per_l", required=True),
                   "concentration_mol_per_l")
    kb, pkb = _constant_pair(kw, "kb", "pkb")
    kw_value = _kw_value(kw)
    oh = _weak_ion(conc, kb, kw_value)
    return _ph_out("weak_base_ph", kw_value / oh, kw_value, digits,
                   rounding,
                   {"concentration_mol_per_l": conc, "kb": kb,
                    "pkb": pkb,
                    "percent_dissociation":
                        100.0 * kb / (kb + oh) if conc else 0.0})


def _op_buffer_ph(kw, digits, rounding):
    _only(kw, ("ka", "pka", "acid_concentration_mol_per_l",
               "base_concentration_mol_per_l", "acid_moles",
               "base_moles"))
    _ka, pka = _constant_pair(kw, "ka", "pka")
    acid = _get(kw, "acid_concentration_mol_per_l", "acid_moles")
    base = _get(kw, "base_concentration_mol_per_l", "base_moles")
    if acid is None or base is None:
        raise StatsError("buffer_ph needs acid and base amounts "
                         "(concentrations or moles)")
    _pos(acid, "acid amount")
    _pos(base, "base amount")
    ph = pka + math.log10(base / acid)
    return _finish("buffer_ph", ph, "", digits, rounding,
                   {"pka": pka, "base_to_acid_ratio": base / acid,
                    "note": "Henderson-Hasselbalch approximation"},
                   f"pH = {fmt(ph, digits, rounding)}")


def _op_acid_constant(kw, digits, rounding):
    _only(kw, ("ka", "pka"))
    ka, pka = _constant_pair(kw, "ka", "pka")
    return _multi("acid_constant", {"ka": (ka, ""), "pka": (pka, "")},
                  digits, rounding,
                  "pka" if kw.get("ka") is not None else "ka")


def _op_base_constant(kw, digits, rounding):
    _only(kw, ("kb", "pkb"))
    kb, pkb = _constant_pair(kw, "kb", "pkb")
    return _multi("base_constant", {"kb": (kb, ""), "pkb": (pkb, "")},
                  digits, rounding,
                  "pkb" if kw.get("kb") is not None else "kb")


def _op_strong_acid_base_mix(kw, digits, rounding):
    _only(kw, ("h_moles", "oh_moles", "total_volume_l",
               "ion_product_kw"))
    h_moles = _nonneg(_get(kw, "h_moles", required=True), "h_moles")
    oh_moles = _nonneg(_get(kw, "oh_moles", required=True), "oh_moles")
    volume = _pos(_get(kw, "total_volume_l", required=True),
                  "total_volume_l")
    kw_value = _kw_value(kw)
    net = (h_moles - oh_moles) / volume
    if net >= 0:
        h = _strong_h(net, kw_value)
    else:
        h = kw_value / _strong_h(-net, kw_value)
    return _ph_out("strong_acid_base_mix", h, kw_value, digits, rounding,
                   {"h_moles": h_moles, "oh_moles": oh_moles,
                    "total_volume_l": volume,
                    "excess": "acid" if net > 0 else
                    "base" if net < 0 else "neither (neutralised)"})


def _op_titration_volume(kw, digits, rounding):
    _only(kw, ("acid_concentration_mol_per_l", "acid_volume_l",
               "base_concentration_mol_per_l", "base_volume_l",
               "protons", "hydroxides"))
    acid_c = _pos(_get(kw, "acid_concentration_mol_per_l", required=True),
                  "acid_concentration_mol_per_l")
    base_c = _pos(_get(kw, "base_concentration_mol_per_l", required=True),
                  "base_concentration_mol_per_l")
    acid_v, base_v = _get(kw, "acid_volume_l"), _get(kw, "base_volume_l")
    if (acid_v is None) == (base_v is None):
        raise StatsError("titration_volume needs exactly one of "
                         "acid_volume_l, base_volume_l")
    protons = _int_param(kw, "protons", default=1, hi=10)
    hydroxides = _int_param(kw, "hydroxides", default=1, hi=10)
    if acid_v is None:
        _pos(base_v, "base_volume_l")
        acid_v = base_c * base_v * hydroxides / (acid_c * protons)
        solved = "acid_volume_l"
    else:
        _pos(acid_v, "acid_volume_l")
        base_v = acid_c * acid_v * protons / (base_c * hydroxides)
        solved = "base_volume_l"
    fields = {"acid_volume_l": (acid_v, "L"),
              "base_volume_l": (base_v, "L"),
              "equivalents_mol": (acid_c * acid_v * protons, "mol")}
    return _multi("titration_volume", fields, digits, rounding, solved,
                  {"protons": protons, "hydroxides": hydroxides})


def _equilibrium_species(kw, initial=False):
    reactants = _species_list(kw, "reactants")
    products = _species_list(kw, "products")
    key = "initial_concentration_mol_per_l" if initial \
        else "concentration_mol_per_l"
    for name, group in (("reactants", reactants), ("products", products)):
        _reject_species_fields(group, ("moles", "mass_g"), name)
        for sp in group:
            value = sp.get(key)
            if value is None and initial:
                value = sp.get("concentration_mol_per_l")
            if value is None:
                raise StatsError(f"{name} ({sp['formula']}): missing "
                                 f"{key}")
            sp["concentration"] = value
    return reactants, products


def _log_q(reactants, products, concentrations=None):
    total = 0.0
    for sign, group in ((-1, reactants), (1, products)):
        for i, sp in enumerate(group):
            conc = concentrations[sign, i] if concentrations is not None \
                else sp["concentration"]
            if conc <= 0:
                return math.inf if sign < 0 else -math.inf
            total += sign * sp["coefficient"] * math.log(conc)
    return total


def _op_reaction_quotient(kw, digits, rounding):
    _only(kw, ("reactants", "products", "k"))
    reactants, products = _equilibrium_species(kw)
    for group in (reactants, products):
        for sp in group:
            _pos(sp["concentration"], "concentration_mol_per_l")
    log_q = _log_q(reactants, products)
    if log_q < -745:
        raise StatsError("reaction quotient underflows float range; "
                         "concentrations are extreme")
    try:
        q = math.exp(log_q)
    except OverflowError:
        raise StatsError("reaction quotient overflows; concentrations "
                         "are extreme")
    extra = {"log10_q": log_q / math.log(10)}
    formatted = f"Q = {fmt(q, digits, rounding)}"
    if kw.get("k") is not None:
        k = _pos(num(kw["k"], "k"), "k")
        extra["k"] = k
        if abs(log_q - math.log(k)) <= 1e-12:
            direction = "at equilibrium"
        elif log_q < math.log(k):
            direction = "forward (toward products)"
        else:
            direction = "reverse (toward reactants)"
        extra["direction"] = direction
        formatted += f"; K = {fmt(k, digits, rounding)}: {direction}"
    return _finish("reaction_quotient", q, "", digits, rounding, extra,
                   formatted)


def _op_equilibrium_extent(kw, digits, rounding):
    _only(kw, ("reactants", "products", "k"))
    reactants, products = _equilibrium_species(kw, initial=True)
    k = _pos(_get(kw, "k", required=True), "k")
    for group in (reactants, products):
        for sp in group:
            _nonneg(sp["concentration"],
                    "initial_concentration_mol_per_l")
    lo = -min(sp["concentration"] / sp["coefficient"] for sp in products)
    hi = min(sp["concentration"] / sp["coefficient"] for sp in reactants)
    if hi <= lo:
        raise StatsError("no material on either side; equilibrium "
                         "extent is undefined")
    log_k = math.log(k)

    def log_q_at(extent):
        concs = {}
        for i, sp in enumerate(reactants):
            concs[-1, i] = sp["concentration"] \
                - extent * sp["coefficient"]
        for i, sp in enumerate(products):
            concs[1, i] = sp["concentration"] \
                + extent * sp["coefficient"]
        return _log_q(reactants, products, concs)

    for _ in range(200):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if log_q_at(mid) < log_k:
            lo = mid
        else:
            hi = mid
    extent = (lo + hi) / 2

    def rows(group, sign):
        return [{"formula": sp["formula"],
                 "coefficient": sp["coefficient"],
                 "initial_concentration_mol_per_l": sp["concentration"],
                 "equilibrium_concentration_mol_per_l":
                     max(0.0, sp["concentration"]
                         + sign * extent * sp["coefficient"])}
                for sp in group]

    extra = {"k": k, "extent_mol_per_l": extent,
             "reactants": rows(reactants, -1),
             "products": rows(products, 1),
             "note": "concentrations stand in for activities; omit "
                     "pure solids/liquids"}
    formatted = (f"extent = {fmt(extent, digits, rounding)} mol/L; "
                 + ", ".join(
                     f"[{r['formula']}] = "
                     f"{fmt(r['equilibrium_concentration_mol_per_l'], digits, rounding)} mol/L"
                     for r in extra["reactants"] + extra["products"]))
    return _finish("equilibrium_extent", extent, "mol/L", digits,
                   rounding, extra, formatted)


def _op_delta_g_from_k(kw, digits, rounding):
    _only(kw, ("k", "temperature_k"))
    k = _pos(_get(kw, "k", required=True), "k")
    temp = _temperature(kw)
    delta_g = -GAS_CONSTANT * temp * math.log(k) / 1000.0
    return _finish("delta_g_from_k", delta_g, "kJ/mol", digits, rounding,
                   {"k": k, "temperature_k": temp,
                    "spontaneous_forward": delta_g < 0},
                   f"ΔG° = {fmt(delta_g, digits, rounding)} kJ/mol")


def _op_k_from_delta_g(kw, digits, rounding):
    _only(kw, ("delta_g_kj_per_mol", "temperature_k"))
    delta_g = _get(kw, "delta_g_kj_per_mol", required=True)
    temp = _temperature(kw)
    exponent = -delta_g * 1000.0 / (GAS_CONSTANT * temp)
    if abs(exponent) > 700:
        raise StatsError("equilibrium constant over/underflows float "
                         "range for this ΔG°")
    k = math.exp(exponent)
    return _finish("k_from_delta_g", k, "", digits, rounding,
                   {"delta_g_kj_per_mol": delta_g, "temperature_k": temp,
                    "log10_k": exponent / math.log(10)},
                   f"K = {fmt(k, digits, rounding)}")


def _op_kp_kc(kw, digits, rounding):
    _only(kw, ("kc", "kp", "delta_n_gas", "temperature_k"))
    if (kw.get("kc") is None) == (kw.get("kp") is None):
        raise StatsError("kp_kc needs exactly one of kc, kp")
    delta_n = _get(kw, "delta_n_gas", required=True)
    temp = _temperature(kw)
    # R in L*atm/(mol*K) for Kp in atm, Kc in mol/L.
    factor = (0.082057366080960 * temp) ** delta_n
    if kw.get("kc") is not None:
        kc = _pos(num(kw["kc"], "kc"), "kc")
        kp = kc * factor
        primary = "kp"
    else:
        kp = _pos(num(kw["kp"], "kp"), "kp")
        kc = kp / factor
        primary = "kc"
    return _multi("kp_kc", {"kc": (kc, ""), "kp": (kp, "")}, digits,
                  rounding, primary,
                  {"delta_n_gas": delta_n, "temperature_k": temp,
                   "note": "Kp in atm, Kc in mol/L"})


def _op_vant_hoff(kw, digits, rounding):
    _only(kw, ("k1", "temperature1_k", "temperature2_k",
               "delta_h_j_per_mol"))
    k1 = _pos(_get(kw, "k1", required=True), "k1")
    t1 = _pos(_get(kw, "temperature1_k", required=True), "temperature1_k")
    t2 = _pos(_get(kw, "temperature2_k", required=True), "temperature2_k")
    delta_h = _get(kw, "delta_h_j_per_mol", required=True)
    exponent = -delta_h / GAS_CONSTANT * (1 / t2 - 1 / t1)
    if abs(math.log(k1) + exponent) > 700:
        raise StatsError("k2 over/underflows float range")
    k2 = k1 * math.exp(exponent)
    return _finish("vant_hoff", k2, "", digits, rounding,
                   {"k1": k1, "temperature1_k": t1, "temperature2_k": t2,
                    "delta_h_j_per_mol": delta_h,
                    "note": "ΔH° assumed temperature-independent"},
                   f"K2 = {fmt(k2, digits, rounding)}")


def _op_gibbs_free_energy(kw, digits, rounding):
    _only(kw, ("delta_h_j_per_mol", "delta_s_j_per_mol_k",
               "temperature_k"))
    delta_h = _get(kw, "delta_h_j_per_mol", required=True)
    delta_s = _get(kw, "delta_s_j_per_mol_k", required=True)
    temp = _temperature(kw)
    delta_g = (delta_h - temp * delta_s) / 1000.0
    return _finish("gibbs_free_energy", delta_g, "kJ/mol", digits,
                   rounding,
                   {"delta_h_j_per_mol": delta_h,
                    "delta_s_j_per_mol_k": delta_s,
                    "temperature_k": temp,
                    "spontaneous_forward": delta_g < 0},
                   f"ΔG = {fmt(delta_g, digits, rounding)} kJ/mol")


def _op_nernst(kw, digits, rounding):
    _only(kw, ("standard_potential_v", "electrons", "reaction_quotient",
               "temperature_k"))
    e0 = _get(kw, "standard_potential_v", required=True)
    electrons = _int_param(kw, "electrons", hi=1000)
    q = _pos(_get(kw, "reaction_quotient", required=True),
             "reaction_quotient")
    temp = _temperature(kw)
    potential = e0 - GAS_CONSTANT * temp / (electrons * FARADAY) \
        * math.log(q)
    return _finish("nernst", potential, "V", digits, rounding,
                   {"standard_potential_v": e0, "electrons": electrons,
                    "reaction_quotient": q, "temperature_k": temp,
                    "delta_g_kj_per_mol":
                        -electrons * FARADAY * potential / 1000.0,
                    "spontaneous_forward": potential > 0},
                   f"E = {fmt(potential, digits, rounding)} V")


def _op_cell_potential(kw, digits, rounding):
    _only(kw, ("cathode_standard_potential_v",
               "anode_standard_potential_v", "electrons",
               "temperature_k"))
    cathode = _get(kw, "cathode_standard_potential_v", required=True)
    anode = _get(kw, "anode_standard_potential_v", required=True)
    temp = _temperature(kw)
    e_cell = cathode - anode
    extra = {"cathode_standard_potential_v": cathode,
             "anode_standard_potential_v": anode,
             "temperature_k": temp, "spontaneous": e_cell > 0}
    if kw.get("electrons") is not None:
        electrons = _int_param(kw, "electrons", hi=1000)
        extra["electrons"] = electrons
        extra["delta_g_kj_per_mol"] = \
            -electrons * FARADAY * e_cell / 1000.0
        extra["log10_k"] = electrons * FARADAY * e_cell \
            / (GAS_CONSTANT * temp * math.log(10))
    return _finish("cell_potential", e_cell, "V", digits, rounding,
                   extra, f"E°cell = {fmt(e_cell, digits, rounding)} V")


def _decay_fraction(half_life, elapsed):
    exponent = -math.log(2) * elapsed / half_life
    return math.exp(exponent) if exponent > -745 else 0.0


def _op_radioactive_decay(kw, digits, rounding):
    _only(kw, ("initial_amount", "half_life", "elapsed_time",
               "amount_unit"))
    initial = _nonneg(_get(kw, "initial_amount", required=True),
                      "initial_amount")
    half_life = _pos(_get(kw, "half_life", required=True), "half_life")
    elapsed = _nonneg(_get(kw, "elapsed_time", required=True),
                      "elapsed_time")
    unit = kw.get("amount_unit", "")
    if not isinstance(unit, str) or len(unit) > 30:
        raise StatsError("amount_unit must be a short string")
    fraction = _decay_fraction(half_life, elapsed)
    remaining = initial * fraction
    fields = {"remaining_amount": (remaining, unit),
              "decayed_amount": (initial - remaining, unit),
              "fraction_remaining": (fraction, ""),
              "percent_remaining": (100.0 * fraction, "%"),
              "half_lives_elapsed": (elapsed / half_life, ""),
              "decay_constant_per_time_unit":
                  (math.log(2) / half_life, "")}
    return _multi("radioactive_decay", fields, digits, rounding,
                  "remaining_amount",
                  {"initial_amount": initial, "half_life": half_life,
                   "elapsed_time": elapsed})


def _op_decay_time(kw, digits, rounding):
    _only(kw, ("half_life", "fraction_remaining", "initial_amount",
               "remaining_amount"))
    half_life = _pos(_get(kw, "half_life", required=True), "half_life")
    fraction = _get(kw, "fraction_remaining")
    initial, remaining = _get(kw, "initial_amount"), \
        _get(kw, "remaining_amount")
    if fraction is None:
        if initial is None or remaining is None:
            raise StatsError("decay_time needs fraction_remaining, or "
                             "initial_amount + remaining_amount")
        _pos(initial, "initial_amount")
        _pos(remaining, "remaining_amount")
        fraction = remaining / initial
    elif initial is not None or remaining is not None:
        raise StatsError("give fraction_remaining or "
                         "initial/remaining amounts, not both")
    if not 0 < fraction <= 1:
        raise StatsError("fraction_remaining must be in (0, 1]")
    elapsed = -half_life * math.log(fraction) / math.log(2)
    return _finish("decay_time", elapsed, "", digits, rounding,
                   {"half_life": half_life,
                    "fraction_remaining": fraction,
                    "half_lives_elapsed": elapsed / half_life,
                    "note": "elapsed time in the same unit as half_life"},
                   f"elapsed time = {fmt(elapsed, digits, rounding)} "
                   "(half-life units)")


def _op_decay_constant(kw, digits, rounding):
    _only(kw, ("half_life", "decay_constant"))
    if (kw.get("half_life") is None) == (kw.get("decay_constant") is None):
        raise StatsError("decay_constant needs exactly one of "
                         "half_life, decay_constant")
    if kw.get("half_life") is not None:
        half_life = _pos(num(kw["half_life"], "half_life"), "half_life")
        constant = math.log(2) / half_life
        primary = "decay_constant"
    else:
        constant = _pos(num(kw["decay_constant"], "decay_constant"),
                        "decay_constant")
        half_life = math.log(2) / constant
        primary = "half_life"
    fields = {"half_life": (half_life, ""),
              "decay_constant": (constant, "1/time"),
              "mean_lifetime": (1.0 / constant, "")}
    return _multi("decay_constant", fields, digits, rounding, primary,
                  {"note": "time units are the caller's, consistently"})


def _op_carbon14_age(kw, digits, rounding):
    _only(kw, ("fraction_remaining", "half_life_years"))
    fraction = _get(kw, "fraction_remaining", required=True)
    if not 0 < fraction <= 1:
        raise StatsError("fraction_remaining must be in (0, 1]")
    half_life = _pos(_get(kw, "half_life_years", default=5730.0),
                     "half_life_years")
    age = -half_life * math.log(fraction) / math.log(2)
    return _finish("carbon14_age", age, "years", digits, rounding,
                   {"fraction_remaining": fraction,
                    "half_life_years": half_life,
                    "note": "physical half-life; conventional "
                            "radiocarbon ages use 5568 years and "
                            "calibration"},
                   f"age = {fmt(age, digits, rounding)} years")


def _op_first_order_kinetics(kw, digits, rounding):
    _only(kw, ("initial_concentration", "rate_constant", "time"))
    initial = _nonneg(_get(kw, "initial_concentration", required=True),
                      "initial_concentration")
    rate = _nonneg(_get(kw, "rate_constant", required=True),
                   "rate_constant")
    time = _nonneg(_get(kw, "time", required=True), "time")
    exponent = -rate * time
    fraction = math.exp(exponent) if exponent > -745 else 0.0
    fields = {"concentration": (initial * fraction, "mol/L"),
              "fraction_remaining": (fraction, "")}
    extra = {"initial_concentration": initial, "rate_constant": rate,
             "time": time}
    if rate > 0:
        extra["half_life"] = math.log(2) / rate
    return _multi("first_order_kinetics", fields, digits, rounding,
                  "concentration", extra)


def _op_ideal_gas(kw, digits, rounding):
    _only(kw, ("pressure_pa", "volume_m3", "moles", "temperature_k",
               "mass_g", "formula", "molar_mass_g_per_mol"))
    pressure, volume = _get(kw, "pressure_pa"), _get(kw, "volume_m3")
    moles, temp = _get(kw, "moles"), _get(kw, "temperature_k")
    molar_mass, formula = _molar_mass_param(kw)
    if kw.get("mass_g") is not None:
        if molar_mass is None:
            raise StatsError("mass_g needs formula or "
                             "molar_mass_g_per_mol")
        mass_moles = _nonneg(num(kw["mass_g"], "mass_g"), "mass_g") \
            / molar_mass
        if moles is None:
            moles = mass_moles
        else:
            _close(mass_moles, moles, "moles")
    values = {"pressure_pa": pressure, "volume_m3": volume,
              "moles": moles, "temperature_k": temp}
    for name, value in values.items():
        if value is not None:
            _pos(value, name)
    given = [n for n, v in values.items() if v is not None]
    if len(given) < 3:
        raise StatsError("ideal_gas needs at least 3 of pressure_pa, "
                         "volume_m3, moles, temperature_k")
    if pressure is None:
        pressure = moles * GAS_CONSTANT * temp / volume
    elif volume is None:
        volume = moles * GAS_CONSTANT * temp / pressure
    elif moles is None:
        moles = pressure * volume / (GAS_CONSTANT * temp)
    elif temp is None:
        temp = pressure * volume / (moles * GAS_CONSTANT)
    _close(pressure * volume, moles * GAS_CONSTANT * temp, "P*V")
    fields = {"pressure_pa": (pressure, "Pa"),
              "volume_m3": (volume, "m^3"),
              "volume_l": (volume * 1000.0, "L"),
              "moles": (moles, "mol"),
              "temperature_k": (temp, "K")}
    extra = {"solved_for": [n for n in values if n not in given]}
    if formula is not None:
        extra["formula"] = formula
        fields["mass_g"] = (moles * molar_mass, "g")
    return _multi("ideal_gas", fields, digits, rounding,
                  extra["solved_for"][0] if extra["solved_for"]
                  else "pressure_pa", extra)


def _op_calorimetry(kw, digits, rounding):
    _only(kw, ("mass_g", "specific_heat_j_per_g_k", "delta_t_k",
               "initial_temperature_k", "final_temperature_k"))
    mass = _pos(_get(kw, "mass_g", required=True), "mass_g")
    specific = _pos(_get(kw, "specific_heat_j_per_g_k", required=True),
                    "specific_heat_j_per_g_k")
    delta_t = _get(kw, "delta_t_k")
    initial, final = _get(kw, "initial_temperature_k"), \
        _get(kw, "final_temperature_k")
    if delta_t is not None and (initial is not None or final is not None):
        raise StatsError("give delta_t_k or initial/final temperature, "
                         "not both")
    if delta_t is None:
        if initial is None or final is None:
            raise StatsError("calorimetry needs delta_t_k or "
                             "initial_temperature_k + "
                             "final_temperature_k")
        delta_t = final - initial
    heat = mass * specific * delta_t
    return _finish("calorimetry", heat, "J", digits, rounding,
                   {"mass_g": mass,
                    "specific_heat_j_per_g_k": specific,
                    "delta_t_k": delta_t,
                    "heat_kj": heat / 1000.0,
                    "direction": "absorbed" if heat > 0 else
                    "released" if heat < 0 else "none"},
                   f"q = {fmt(heat, digits, rounding)} J")


_OPS = {
    "constants": _op_constants,
    "element": _op_element,
    "elements": _op_elements,
    "parse_formula": _op_parse_formula,
    "molar_mass": lambda kw, d, r: _molar_mass_out("molar_mass", kw, d, r),
    "composition": lambda kw, d, r: _molar_mass_out("composition", kw,
                                                    d, r),
    "mass_percent": _op_mass_percent,
    "empirical_formula": _op_empirical_formula,
    "empirical_from_percent": _op_empirical_from_percent,
    "molecular_formula": _op_molecular_formula,
    "amount": _op_amount,
    "limiting_reagent": _op_limiting_reagent,
    "percent_yield": _op_percent_yield,
    "stoichiometric_conversion": _op_stoichiometric_conversion,
    "balance_check": _op_balance_check,
    "balance_equation": _op_balance_equation,
    "molarity": _op_molarity,
    "dilution": _op_dilution,
    "molality": _op_molality,
    "ph": _op_ph,
    "strong_acid_ph": _op_strong_acid_ph,
    "strong_base_ph": _op_strong_base_ph,
    "weak_acid_ph": _op_weak_acid_ph,
    "weak_base_ph": _op_weak_base_ph,
    "buffer_ph": _op_buffer_ph,
    "acid_constant": _op_acid_constant,
    "base_constant": _op_base_constant,
    "strong_acid_base_mix": _op_strong_acid_base_mix,
    "titration_volume": _op_titration_volume,
    "reaction_quotient": _op_reaction_quotient,
    "equilibrium_extent": _op_equilibrium_extent,
    "delta_g_from_k": _op_delta_g_from_k,
    "k_from_delta_g": _op_k_from_delta_g,
    "kp_kc": _op_kp_kc,
    "vant_hoff": _op_vant_hoff,
    "gibbs_free_energy": _op_gibbs_free_energy,
    "nernst": _op_nernst,
    "cell_potential": _op_cell_potential,
    "radioactive_decay": _op_radioactive_decay,
    "decay_time": _op_decay_time,
    "decay_constant": _op_decay_constant,
    "carbon14_age": _op_carbon14_age,
    "first_order_kinetics": _op_first_order_kinetics,
    "ideal_gas": _op_ideal_gas,
    "calorimetry": _op_calorimetry,
}


def chemistry(op, digits=None, rounding="half_even", **kw):
    """Dispatch a chemistry op. See module docstring."""
    if rounding not in ROUNDING:
        raise StatsError(f"rounding must be one of {sorted(ROUNDING)}")
    if isinstance(digits, bool):
        raise StatsError("digits must be an integer 0..15")
    fmt(0.0, digits, rounding)  # validates digits eagerly
    if not isinstance(op, str) or op not in _OPS:
        raise StatsError(f"unknown chemistry op {op!r}; one of "
                         f"{sorted(_OPS)}")
    return _OPS[op](kw, digits, rounding)
