#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_chemistry -v"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chemistry import ELEMENT_DATA_VERSION, StatsError, chemistry  # noqa: E402

R = 8.31446261815324
F = 96485.33212
NA = 6.02214076e23


class Elements(unittest.TestCase):
    def test_known_values_and_version(self):
        fe = chemistry("element", symbol="Fe")
        self.assertEqual(fe["atomic_number"], 26)
        self.assertEqual(fe["atomic_weight"], 55.845)
        self.assertTrue(fe["standard_atomic_weight"])
        self.assertEqual(fe["element_data_version"],
                         "CIAAW-2021-abridged")
        self.assertEqual(ELEMENT_DATA_VERSION, "CIAAW-2021-abridged")
        self.assertEqual(chemistry("element", name="oxygen")
                         ["symbol"], "O")
        self.assertEqual(chemistry("element", name="aluminum")
                         ["symbol"], "Al")
        self.assertEqual(chemistry("element", atomic_number=79)
                         ["symbol"], "Au")
        self.assertEqual(chemistry("element", symbol="H")
                         ["atomic_weight"], 1.008)

    def test_no_standard_atomic_weight_flagged(self):
        tc = chemistry("element", symbol="Tc")
        self.assertFalse(tc["standard_atomic_weight"])
        self.assertEqual(tc["atomic_weight"], 98.0)
        self.assertIn("no standard atomic weight", tc["formatted"])
        mm = chemistry("molar_mass", formula="TcO2")
        self.assertEqual(mm["elements_without_standard_atomic_weight"],
                         ["Tc"])
        self.assertIn("approximate", mm["note"])

    def test_elements_list_and_query(self):
        all_ = chemistry("elements")
        self.assertEqual(all_["count"], 118)
        self.assertEqual(len(all_["result"]), 118)
        self.assertEqual(all_["result"][0]["symbol"], "H")
        self.assertEqual(all_["result"][-1]["symbol"], "Og")
        iron = chemistry("elements", query="iron")
        self.assertEqual([r["symbol"] for r in iron["result"]], ["Fe"])
        self.assertEqual(chemistry("elements", query="zzzzz")["count"], 0)

    def test_element_errors(self):
        for kw in ({}, {"symbol": "Fe", "name": "iron"},
                   {"symbol": "fe"}, {"symbol": "Xx"},
                   {"name": "unobtanium"}, {"atomic_number": 0},
                   {"atomic_number": 119}, {"atomic_number": 26.5}):
            with self.assertRaises(StatsError, msg=str(kw)):
                chemistry("element", **kw)

    def test_constants(self):
        self.assertEqual(chemistry("constants", name="avogadro")
                         ["result"], NA)
        self.assertEqual(chemistry("constants", name="R")["result"], R)
        table = chemistry("constants")["result"]
        self.assertEqual(table["faraday"]["unit"], "C/mol")
        self.assertEqual(chemistry("constants")
                         ["element_data_version"], ELEMENT_DATA_VERSION)
        with self.assertRaises(StatsError):
            chemistry("constants", name="warp_factor")


class FormulaParser(unittest.TestCase):
    def parse(self, formula):
        return chemistry("parse_formula", formula=formula)

    def test_simple_and_nested_groups(self):
        self.assertEqual(self.parse("H2O")["composition"],
                         {"H": 2, "O": 1})
        self.assertEqual(self.parse("Ca(OH)2")["composition"],
                         {"Ca": 1, "H": 2, "O": 2})
        self.assertEqual(self.parse("Al2(SO4)3")["composition"],
                         {"Al": 2, "O": 12, "S": 3})
        self.assertEqual(self.parse("K4[Fe(CN)6]")["composition"],
                         {"C": 6, "Fe": 1, "K": 4, "N": 6})
        self.assertEqual(self.parse("Mg{OH}2")["composition"],
                         {"H": 2, "Mg": 1, "O": 2})
        # Case-sensitive symbols: cobalt vs carbon + oxygen.
        self.assertEqual(self.parse("Co")["composition"], {"Co": 1})
        self.assertEqual(self.parse("CO")["composition"],
                         {"C": 1, "O": 1})
        self.assertEqual(self.parse("NO")["composition"],
                         {"N": 1, "O": 1})
        self.assertEqual(self.parse("No")["composition"], {"No": 1})

    def test_hydrates(self):
        expected = {"Cu": 1, "H": 10, "O": 9, "S": 1}
        for formula in ("CuSO4·5H2O", "CuSO4.5H2O", "CuSO4•5H2O",
                        "CuSO4*5H2O", "CuSO4 · 5H2O"):
            self.assertEqual(self.parse(formula)["composition"],
                             expected, formula)
        hemi = self.parse("CaSO4·0.5H2O")
        self.assertEqual(hemi["composition"],
                         {"Ca": 1, "H": 1, "O": 4.5, "S": 1})
        self.assertEqual(hemi["empirical_formula"], "Ca2H2O9S2")

    def test_charges(self):
        cases = {"SO4^2-": -2, "NH4^+": 1, "NH4+": 1, "OH-": -1,
                 "Ca2+": 2, "Fe3+": 3, "SO42-": -2, "O2-": -2,
                 "O2^-": -1, "[Fe(CN)6]^4-": -4, "[Fe(CN)6]4-": -4,
                 "H^+": 1, "H2^+": 1, "MnO4-": -1, "NO3-": -1,
                 "CO32-": -2, "PO43-": -3, "SO4 2-": -2,
                 "Hg22+": 2, "ClO4-": -1, "H3O+": 1}
        for formula, charge in cases.items():
            self.assertEqual(self.parse(formula)["charge"], charge,
                             formula)
        self.assertEqual(self.parse("SO4^2-")["composition"],
                         {"O": 4, "S": 1})
        self.assertEqual(self.parse("Ca2+")["composition"], {"Ca": 1})
        self.assertEqual(self.parse("H2^+")["composition"], {"H": 2})
        self.assertEqual(self.parse("NH4+")["composition"],
                         {"H": 4, "N": 1})
        self.assertEqual(self.parse("SO42-")["composition"],
                         {"O": 4, "S": 1})

    def test_unicode_and_leading_coefficient(self):
        self.assertEqual(self.parse("H₂O")["composition"],
                         {"H": 2, "O": 1})
        sulfate = self.parse("SO₄²⁻")
        self.assertEqual(sulfate["composition"], {"O": 4, "S": 1})
        self.assertEqual(sulfate["charge"], -2)
        two = self.parse("2H2O")
        self.assertEqual(two["coefficient"], 2)
        self.assertEqual(two["composition"], {"H": 4, "O": 2})
        self.assertEqual(two["empirical_formula"], "H2O")

    def test_empirical_and_hill(self):
        self.assertEqual(self.parse("C6H12O6")["empirical_formula"],
                         "CH2O")
        self.assertEqual(self.parse("H2O2")["empirical_formula"], "HO")
        self.assertEqual(self.parse("C2H6O")["hill_formula"], "C2H6O")
        self.assertEqual(self.parse("NaCl")["hill_formula"], "ClNa")
        # Charge scales with the empirical unit; fractional would not.
        self.assertEqual(self.parse("C2O4^2-")["empirical_formula"],
                         "CO2^-")
        self.assertEqual(self.parse("H2^+")["empirical_formula"], "H2^+")

    def test_parser_errors_and_caps(self):
        bad = ["", "  ", "h2o", "Xx", "Cx", "H0", "H02", "Ca(OH",
                "CaOH)", "()", "H2O·", "·H2O", "SO4^", "SO4^2",
                "SO4^^2-", "2+", "+", "H2O!", "[13C]", "H-2",
                "H100001", "(H100000)11", "(" * 17 + "H" + ")" * 17,
                "H" * 501, "Fe^101+"]
        for formula in bad:
            with self.assertRaises(StatsError, msg=formula):
                self.parse(formula)
        with self.assertRaises(StatsError):
            chemistry("parse_formula", formula=42)


class MolarMassComposition(unittest.TestCase):
    def test_known_molar_masses(self):
        # CIAAW 2021 abridged weights, summed by hand.
        cases = {"H2O": 2 * 1.008 + 15.999,
                 "CO2": 12.011 + 2 * 15.999,
                 "C6H12O6": 6 * 12.011 + 12 * 1.008 + 6 * 15.999,
                 "NaCl": 22.990 + 35.45,
                 "Ca(OH)2": 40.078 + 2 * (15.999 + 1.008),
                 "CuSO4·5H2O": 63.546 + 32.06 + 9 * 15.999 + 10 * 1.008}
        for formula, expected in cases.items():
            r = chemistry("molar_mass", formula=formula)
            self.assertAlmostEqual(r["result"], expected, places=9,
                                   msg=formula)
            self.assertEqual(r["unit"], "g/mol")
            self.assertIn("g/mol", r["formatted"])
        self.assertAlmostEqual(
            chemistry("molar_mass", formula="H2O")["result"], 18.015)
        self.assertAlmostEqual(
            chemistry("molar_mass", formula="CuSO4·5H2O")["result"],
            249.677, places=3)

    def test_composition_percents(self):
        r = chemistry("composition", formula="H2O")
        detail = r["composition_detail"]
        self.assertAlmostEqual(detail["H"]["mass_percent"],
                               100 * 2.016 / 18.015, places=9)
        self.assertAlmostEqual(
            sum(d["mass_percent"] for d in detail.values()), 100.0,
            places=9)
        self.assertAlmostEqual(
            chemistry("mass_percent", formula="H2O", element="O")
            ["result"], 100 * 15.999 / 18.015, places=9)
        self.assertEqual(
            chemistry("mass_percent", formula="H2O", element="Na")
            ["result"], 0.0)
        with self.assertRaises(StatsError):
            chemistry("mass_percent", formula="H2O", element="Xx")

    def test_empirical_and_molecular(self):
        self.assertEqual(
            chemistry("empirical_formula", formula="C6H12O6")["result"],
            "CH2O")
        self.assertEqual(
            chemistry("empirical_formula",
                      composition={"C": 2, "H": 4})["result"], "CH2")
        # Glucose percent composition -> CH2O.
        r = chemistry("empirical_from_percent",
                      composition_percent={"C": 40.0, "H": 6.7,
                                           "O": 53.3})
        self.assertEqual(r["result"], "CH2O")
        mol = chemistry("molecular_formula", empirical_formula="CH2O",
                        molar_mass_g_per_mol=180.156)
        self.assertEqual(mol["result"], "C6H12O6")
        self.assertEqual(mol["multiplier"], 6)
        with self.assertRaises(StatsError):
            chemistry("molecular_formula", empirical_formula="CH2O",
                      molar_mass_g_per_mol=100.0)
        with self.assertRaises(StatsError):
            chemistry("empirical_from_percent",
                      composition_percent={"C": 10.0, "H": 10.0})


class Amount(unittest.TestCase):
    def test_mass_moles_particles(self):
        r = chemistry("amount", mass_g=36.03, formula="H2O")
        self.assertAlmostEqual(r["moles"], 2.0, places=9)
        self.assertAlmostEqual(r["particles"], 2 * NA, delta=1e9)
        r = chemistry("amount", moles=0.5, formula="CO2")
        self.assertAlmostEqual(r["mass_g"], 0.5 * 44.009, places=9)
        r = chemistry("amount", particles=NA)
        self.assertAlmostEqual(r["moles"], 1.0, places=12)
        r = chemistry("amount", moles=3, molar_mass_g_per_mol=10)
        self.assertEqual(r["mass_g"], 30.0)

    def test_amount_errors(self):
        for kw in ({}, {"mass_g": 10},                     # no formula
                   {"mass_g": -1, "formula": "H2O"},
                   {"moles": 1, "mass_g": 10, "formula": "H2O"},
                   {"moles": 1, "particles": 5},           # inconsistent
                   {"moles": 1, "formula": "2H2O"}):       # coefficient
            with self.assertRaises(StatsError, msg=str(kw)):
                chemistry("amount", **kw)


class Stoichiometry(unittest.TestCase):
    REACTANTS = [{"formula": "CH4", "moles": 1},
                 {"formula": "O2", "coefficient": 2, "moles": 1}]
    PRODUCTS = [{"formula": "CO2"},
                {"formula": "H2O", "coefficient": 2}]

    def test_limiting_reagent(self):
        r = chemistry("limiting_reagent", reactants=self.REACTANTS,
                      products=self.PRODUCTS)
        self.assertEqual(r["result"], ["O2"])
        self.assertAlmostEqual(r["extent_mol"], 0.5)
        products = {p["formula"]: p for p in r["products"]}
        self.assertAlmostEqual(products["CO2"]["theoretical_moles"], 0.5)
        self.assertAlmostEqual(products["CO2"]["theoretical_mass_g"],
                               0.5 * 44.009, places=9)
        self.assertAlmostEqual(products["H2O"]["theoretical_moles"], 1.0)
        reactants = {p["formula"]: p for p in r["reactants"]}
        self.assertAlmostEqual(reactants["CH4"]["moles_remaining"], 0.5)
        self.assertAlmostEqual(reactants["O2"]["moles_remaining"], 0.0)
        self.assertTrue(reactants["O2"]["limiting"])

    def test_limiting_tie_and_mass_input(self):
        r = chemistry("limiting_reagent", reactants=[
            {"formula": "H2", "coefficient": 2, "mass_g": 4.032},
            {"formula": "O2", "moles": 1}],
            products=[{"formula": "H2O", "coefficient": 2}])
        self.assertEqual(sorted(r["result"]), ["H2", "O2"])
        self.assertAlmostEqual(r["products"][0]["theoretical_mass_g"],
                               2 * 18.015, places=9)

    def test_unbalanced_rejected_unless_waived(self):
        with self.assertRaises(StatsError):
            chemistry("limiting_reagent",
                      reactants=[{"formula": "CH4", "moles": 1}],
                      products=[{"formula": "CO2"}])
        r = chemistry("limiting_reagent",
                      reactants=[{"formula": "CH4", "moles": 1}],
                      products=[{"formula": "CO2"}],
                      check_balance=False)
        self.assertEqual(r["result"], ["CH4"])

    def test_percent_yield(self):
        self.assertAlmostEqual(
            chemistry("percent_yield", theoretical_mass_g=50,
                      actual_mass_g=40)["result"], 80.0)
        r = chemistry("percent_yield", reactants=self.REACTANTS,
                      products=self.PRODUCTS,
                      actual_product_formula="CO2",
                      actual_product_mass_g=0.4 * 44.009)
        self.assertAlmostEqual(r["result"], 80.0, places=9)
        over = chemistry("percent_yield", theoretical_moles=1,
                         actual_moles=1.1)
        self.assertAlmostEqual(over["result"], 110.0)
        self.assertIn("above 100%", over["note"])
        for kw in ({"theoretical_mass_g": 0, "actual_mass_g": 1},
                   {"theoretical_mass_g": 1},
                   {"theoretical_mass_g": 1, "actual_moles": 1}):
            with self.assertRaises(StatsError, msg=str(kw)):
                chemistry("percent_yield", **kw)

    def test_stoichiometric_conversion(self):
        r = chemistry("stoichiometric_conversion",
                      source={"formula": "CH4", "moles": 2},
                      target={"formula": "O2", "coefficient": 2})
        self.assertAlmostEqual(r["target_moles"], 4.0)
        self.assertAlmostEqual(r["target_mass_g"], 4 * 31.998, places=9)
        with self.assertRaises(StatsError):
            chemistry("stoichiometric_conversion",
                      source={"formula": "CH4", "moles": 2},
                      target={"formula": "O2", "moles": 4})

    def test_species_validation(self):
        for reactants in ([], [{"formula": "H2"}],
                          [{"formula": "2H2", "moles": 1}],
                          [{"formula": "H2", "moles": 1, "mass_g": 2}],
                          [{"formula": "H2", "moles": -1}],
                          [{"formula": "H2", "moles": 1, "color": "red"}],
                          [{"formula": "H2", "moles": 1}] * 51):
            with self.assertRaises(StatsError, msg=str(reactants)):
                chemistry("limiting_reagent", reactants=reactants)


class Balancing(unittest.TestCase):
    def test_balance_check(self):
        r = chemistry("balance_check",
                      reactants=[{"formula": "CH4"},
                                 {"formula": "O2", "coefficient": 2}],
                      products=[{"formula": "CO2"},
                                {"formula": "H2O", "coefficient": 2}])
        self.assertTrue(r["result"])
        r = chemistry("balance_check", reactants=["CH4", "O2"],
                      products=["CO2", "H2O"])
        self.assertFalse(r["result"])
        self.assertEqual(r["atom_diff_products_minus_reactants"],
                         {"H": -2, "O": 1})

    def test_balance_equation(self):
        cases = [
            (["CH4", "O2"], ["CO2", "H2O"], [1, 2, 1, 2]),
            (["C2H6", "O2"], ["CO2", "H2O"], [2, 7, 4, 6]),
            (["CO2", "H2O"], ["C6H12O6", "O2"], [6, 6, 1, 6]),
            (["N2", "H2"], ["NH3"], [1, 3, 2]),
            # Redox with charge balance as a row.
            (["MnO4^-", "Fe^2+", "H^+"],
             ["Mn^2+", "Fe^3+", "H2O"], [1, 5, 8, 1, 5, 4]),
            (["CuSO4·5H2O"], ["CuSO4", "H2O"], [1, 1, 5]),
        ]
        for reactants, products, coeffs in cases:
            r = chemistry("balance_equation", reactants=reactants,
                          products=products)
            self.assertEqual(r["coefficients"], coeffs,
                             f"{reactants} -> {products}")
        self.assertEqual(
            chemistry("balance_equation", reactants=["CH4", "O2"],
                      products=["CO2", "H2O"])["result"],
            "CH4 + 2O2 -> CO2 + 2H2O")

    def test_balance_equation_errors(self):
        for reactants, products in (
                (["H2"], ["O2"]),                    # impossible
                (["H2", "O2"], ["H2O", "H2O2"]),     # underdetermined
                (["H2O"], ["H2", "O2", "H2O2"])):    # underdetermined
            with self.assertRaises(StatsError,
                                   msg=f"{reactants}->{products}"):
                chemistry("balance_equation", reactants=reactants,
                          products=products)
        with self.assertRaises(StatsError):
            chemistry("balance_equation",
                      reactants=[{"formula": "H2", "coefficient": 2}],
                      products=["H2"])


class Solutions(unittest.TestCase):
    def test_molarity_all_directions(self):
        r = chemistry("molarity", mass_g=5.844, formula="NaCl",
                      volume_l=0.5)
        self.assertAlmostEqual(r["molarity_mol_per_l"], 0.2, places=9)
        r = chemistry("molarity", molarity_mol_per_l=0.2, volume_l=0.5,
                      formula="NaCl")
        self.assertAlmostEqual(r["moles"], 0.1, places=12)
        self.assertAlmostEqual(r["mass_g"], 5.844, places=9)
        r = chemistry("molarity", moles=0.1, molarity_mol_per_l=0.2)
        self.assertAlmostEqual(r["volume_l"], 0.5, places=12)
        with self.assertRaises(StatsError):
            chemistry("molarity", moles=1)                    # not enough
        with self.assertRaises(StatsError):
            chemistry("molarity", moles=1, volume_l=1,
                       molarity_mol_per_l=2)                  # inconsistent
        with self.assertRaises(StatsError):
            chemistry("molarity", moles=1, volume_l=0)

    def test_dilution_each_unknown(self):
        base = {"c1": 2.0, "v1_l": 0.05, "c2": 0.5, "v2_l": 0.2}
        for missing in base:
            kw = {k: v for k, v in base.items() if k != missing}
            r = chemistry("dilution", **kw)
            self.assertEqual(r["solved_for"], [missing])
            self.assertAlmostEqual(r["initial_concentration_mol_per_l"],
                                   2.0)
            self.assertAlmostEqual(r["final_volume_l"], 0.2)
            self.assertAlmostEqual(r["moles_solute"], 0.1)
        r = chemistry("dilution",
                      initial_concentration_mol_per_l=1,
                      initial_volume_l=0.1, final_volume_l=1)
        self.assertAlmostEqual(r["result"], 0.1)
        with self.assertRaises(StatsError):
            chemistry("dilution", c1=1, v1_l=1)              # too few
        with self.assertRaises(StatsError):
            chemistry("dilution", c1=1, v1_l=1, c2=1, v2_l=2)
        with self.assertRaises(StatsError):
            chemistry("dilution", c1=1, initial_concentration_mol_per_l=1,
                       v1_l=1, v2_l=2)                       # alias clash

    def test_molality(self):
        r = chemistry("molality", mass_g=58.44, formula="NaCl",
                      solvent_mass_kg=0.5)
        self.assertAlmostEqual(r["result"], 2.0, places=9)
        self.assertEqual(r["unit"], "mol/kg")


class Ph(unittest.TestCase):
    def test_ph_conversions(self):
        r = chemistry("ph", ph=3)
        self.assertAlmostEqual(r["h_concentration_mol_per_l"], 1e-3)
        self.assertAlmostEqual(r["poh"], 11.0)
        self.assertAlmostEqual(r["oh_concentration_mol_per_l"], 1e-11)
        self.assertAlmostEqual(
            chemistry("ph", h_concentration_mol_per_l=1e-3)["result"],
            3.0)
        self.assertAlmostEqual(chemistry("ph", poh=11)["result"], 3.0)
        self.assertAlmostEqual(
            chemistry("ph", oh_concentration_mol_per_l=1e-11)["result"],
            3.0)
        for kw in ({}, {"ph": 3, "poh": 11},
                   {"h_concentration_mol_per_l": 0}):
            with self.assertRaises(StatsError, msg=str(kw)):
                chemistry("ph", **kw)

    def test_strong_acid_base(self):
        self.assertAlmostEqual(
            chemistry("strong_acid_ph", concentration_mol_per_l=0.01)
            ["result"], 2.0, places=9)
        self.assertAlmostEqual(
            chemistry("strong_base_ph", concentration_mol_per_l=0.01)
            ["result"], 12.0, places=9)
        self.assertAlmostEqual(
            chemistry("strong_acid_ph", concentration_mol_per_l=0.005,
                      protons=2)["result"], 2.0, places=9)
        # Very dilute strong acid: water autoionisation keeps pH < 7
        # but above the naive -log10(1e-8) = 8.
        dilute = chemistry("strong_acid_ph",
                           concentration_mol_per_l=1e-8)["result"]
        self.assertAlmostEqual(dilute, 6.978, places=3)
        self.assertAlmostEqual(
            chemistry("strong_acid_ph", concentration_mol_per_l=0)
            ["result"], 7.0, places=9)

    def test_weak_acid_base(self):
        # 0.1 M acetic acid, Ka = 1.8e-5 -> pH 2.88.
        r = chemistry("weak_acid_ph", concentration_mol_per_l=0.1,
                      ka=1.8e-5)
        self.assertAlmostEqual(r["result"], 2.875, places=3)
        self.assertAlmostEqual(r["percent_dissociation"], 1.33, places=2)
        # Same via pKa.
        self.assertAlmostEqual(
            chemistry("weak_acid_ph", concentration_mol_per_l=0.1,
                      pka=-math.log10(1.8e-5))["result"],
            r["result"], places=9)
        # 0.1 M ammonia, Kb = 1.8e-5 -> pH 11.12.
        self.assertAlmostEqual(
            chemistry("weak_base_ph", concentration_mol_per_l=0.1,
                      kb=1.8e-5)["result"], 11.125, places=3)
        with self.assertRaises(StatsError):
            chemistry("weak_acid_ph", concentration_mol_per_l=0.1,
                       ka=1.8e-5, pka=4.74)

    def test_buffer_and_constants(self):
        r = chemistry("buffer_ph", pka=4.76,
                      acid_concentration_mol_per_l=0.1,
                      base_concentration_mol_per_l=0.1)
        self.assertAlmostEqual(r["result"], 4.76)
        r = chemistry("buffer_ph", pka=4.76, acid_moles=1, base_moles=10)
        self.assertAlmostEqual(r["result"], 5.76)
        self.assertAlmostEqual(
            chemistry("acid_constant", ka=1.8e-5)["pka"],
            -math.log10(1.8e-5), places=12)
        self.assertAlmostEqual(
            chemistry("base_constant", pkb=4.75)["kb"], 10 ** -4.75)

    def test_mix_and_titration(self):
        neutral = chemistry("strong_acid_base_mix", h_moles=0.01,
                            oh_moles=0.01, total_volume_l=0.2)
        self.assertAlmostEqual(neutral["result"], 7.0, places=9)
        excess = chemistry("strong_acid_base_mix", h_moles=0.02,
                           oh_moles=0.01, total_volume_l=1.0)
        self.assertAlmostEqual(excess["result"], 2.0, places=9)
        self.assertEqual(excess["excess"], "acid")
        r = chemistry("titration_volume",
                      acid_concentration_mol_per_l=0.1, acid_volume_l=0.025,
                      base_concentration_mol_per_l=0.1)
        self.assertAlmostEqual(r["base_volume_l"], 0.025)
        r = chemistry("titration_volume",
                      acid_concentration_mol_per_l=0.1,
                      base_concentration_mol_per_l=0.1, base_volume_l=0.05,
                      protons=2)
        self.assertAlmostEqual(r["acid_volume_l"], 0.025)


class Equilibrium(unittest.TestCase):
    def test_reaction_quotient_direction(self):
        species = dict(
            reactants=[{"formula": "N2", "concentration_mol_per_l": 1},
                       {"formula": "H2", "coefficient": 3,
                        "concentration_mol_per_l": 1}],
            products=[{"formula": "NH3", "coefficient": 2,
                       "concentration_mol_per_l": 0.5}])
        r = chemistry("reaction_quotient", **species)
        self.assertAlmostEqual(r["result"], 0.25)   # 0.5^2 / (1 * 1^3)
        self.assertIn("forward", chemistry(
            "reaction_quotient", k=1.0, **species)["direction"])
        self.assertIn("reverse", chemistry(
            "reaction_quotient", k=0.1, **species)["direction"])
        self.assertIn("equilibrium", chemistry(
            "reaction_quotient", k=0.25, **species)["direction"])
        with self.assertRaises(StatsError):
            chemistry("reaction_quotient",
                      reactants=[{"formula": "H2",
                                  "concentration_mol_per_l": 0}],
                      products=[{"formula": "H2O",
                                 "concentration_mol_per_l": 1}])

    def test_equilibrium_extent_simple(self):
        # A <-> B, K = 3, [A]0 = 1 -> [A] = 0.25, [B] = 0.75.
        r = chemistry("equilibrium_extent",
                      reactants=[{"formula": "C2H6O",
                                  "initial_concentration_mol_per_l": 1}],
                      products=[{"formula": "C2H6O",
                                 "initial_concentration_mol_per_l": 0}],
                      k=3)
        self.assertAlmostEqual(r["extent_mol_per_l"], 0.75, places=9)
        self.assertAlmostEqual(
            r["reactants"][0]["equilibrium_concentration_mol_per_l"],
            0.25, places=9)
        self.assertAlmostEqual(
            r["products"][0]["equilibrium_concentration_mol_per_l"],
            0.75, places=9)

    def test_equilibrium_extent_ammonia_q_equals_k(self):
        r = chemistry("equilibrium_extent", k=0.5, reactants=[
            {"formula": "N2", "initial_concentration_mol_per_l": 1},
            {"formula": "H2", "coefficient": 3,
             "initial_concentration_mol_per_l": 3}],
            products=[{"formula": "NH3", "coefficient": 2,
                       "initial_concentration_mol_per_l": 0}])
        conc = {row["formula"]:
                row["equilibrium_concentration_mol_per_l"]
                for row in r["reactants"] + r["products"]}
        q = conc["NH3"] ** 2 / (conc["N2"] * conc["H2"] ** 3)
        self.assertAlmostEqual(q, 0.5, places=6)
        # Reverse direction: start from product only.
        rev = chemistry("equilibrium_extent", k=3, reactants=[
            {"formula": "H2", "initial_concentration_mol_per_l": 0}],
            products=[{"formula": "H2O",
                       "initial_concentration_mol_per_l": 1}])
        self.assertLess(rev["extent_mol_per_l"], 0)
        self.assertAlmostEqual(
            rev["reactants"][0]["equilibrium_concentration_mol_per_l"],
            0.25, places=9)

    def test_delta_g_and_k_roundtrip(self):
        r = chemistry("delta_g_from_k", k=10)
        self.assertAlmostEqual(
            r["result"], -R * 298.15 * math.log(10) / 1000, places=9)
        self.assertAlmostEqual(r["result"], -5.708, places=3)
        self.assertTrue(r["spontaneous_forward"])
        back = chemistry("k_from_delta_g",
                         delta_g_kj_per_mol=r["result"])
        self.assertAlmostEqual(back["result"], 10.0, places=9)
        self.assertAlmostEqual(
            chemistry("gibbs_free_energy", delta_h_j_per_mol=-10000,
                      delta_s_j_per_mol_k=10)["result"],
            (-10000 - 298.15 * 10) / 1000, places=9)

    def test_kp_kc_and_vant_hoff(self):
        # N2 + 3H2 -> 2NH3: delta_n = -2.
        r = chemistry("kp_kc", kc=0.5, delta_n_gas=-2)
        self.assertAlmostEqual(
            r["kp"], 0.5 * (0.082057366080960 * 298.15) ** -2, places=12)
        back = chemistry("kp_kc", kp=r["kp"], delta_n_gas=-2)
        self.assertAlmostEqual(back["kc"], 0.5, places=12)
        # Endothermic: K grows with temperature.
        hot = chemistry("vant_hoff", k1=1.0, temperature1_k=298.15,
                        temperature2_k=350, delta_h_j_per_mol=50000)
        self.assertGreater(hot["result"], 1.0)
        expected = math.exp(-50000 / R * (1 / 350 - 1 / 298.15))
        self.assertAlmostEqual(hot["result"], expected, places=9)


class Electrochemistry(unittest.TestCase):
    def test_nernst(self):
        # Q = 1 -> E = E0.
        self.assertAlmostEqual(
            chemistry("nernst", standard_potential_v=1.10, electrons=2,
                      reaction_quotient=1)["result"], 1.10)
        # Tenfold Q at 298.15 K, n = 2: -0.05916/2 V.
        r = chemistry("nernst", standard_potential_v=1.10, electrons=2,
                      reaction_quotient=10)
        slope = R * 298.15 * math.log(10) / F
        self.assertAlmostEqual(r["result"], 1.10 - slope / 2, places=12)
        self.assertAlmostEqual(r["result"], 1.0704, places=4)
        self.assertAlmostEqual(r["delta_g_kj_per_mol"],
                               -2 * F * r["result"] / 1000, places=9)
        for kw in ({"standard_potential_v": 1, "electrons": 0,
                    "reaction_quotient": 1},
                   {"standard_potential_v": 1, "electrons": 2,
                    "reaction_quotient": 0},
                   {"standard_potential_v": 1, "electrons": 1.5,
                    "reaction_quotient": 1}):
            with self.assertRaises(StatsError, msg=str(kw)):
                chemistry("nernst", **kw)

    def test_cell_potential(self):
        # Daniell cell: Cu2+/Cu +0.34 V, Zn2+/Zn -0.76 V.
        r = chemistry("cell_potential",
                      cathode_standard_potential_v=0.34,
                      anode_standard_potential_v=-0.76, electrons=2)
        self.assertAlmostEqual(r["result"], 1.10, places=12)
        self.assertTrue(r["spontaneous"])
        self.assertAlmostEqual(r["delta_g_kj_per_mol"],
                               -2 * F * 1.10 / 1000, places=9)
        self.assertAlmostEqual(r["log10_k"],
                               2 * F * 1.10 / (R * 298.15 * math.log(10)),
                               places=9)


class DecayAndKinetics(unittest.TestCase):
    def test_radioactive_decay(self):
        r = chemistry("radioactive_decay", initial_amount=100,
                      half_life=10, elapsed_time=10, amount_unit="g")
        self.assertAlmostEqual(r["remaining_amount"], 50.0)
        self.assertAlmostEqual(r["fraction_remaining"], 0.5)
        self.assertEqual(r["unit"], "g")
        r = chemistry("radioactive_decay", initial_amount=100,
                      half_life=10, elapsed_time=30)
        self.assertAlmostEqual(r["remaining_amount"], 12.5)
        self.assertAlmostEqual(r["half_lives_elapsed"], 3.0)
        self.assertAlmostEqual(r["decay_constant_per_time_unit"],
                               math.log(2) / 10, places=12)
        for kw in ({"initial_amount": 1, "half_life": 0,
                    "elapsed_time": 1},
                   {"initial_amount": 1, "half_life": 1,
                    "elapsed_time": -1}):
            with self.assertRaises(StatsError, msg=str(kw)):
                chemistry("radioactive_decay", **kw)

    def test_decay_time_and_constant(self):
        self.assertAlmostEqual(
            chemistry("decay_time", half_life=10,
                      fraction_remaining=0.25)["result"], 20.0)
        self.assertAlmostEqual(
            chemistry("decay_time", half_life=10, initial_amount=80,
                      remaining_amount=10)["result"], 30.0)
        r = chemistry("decay_constant", half_life=10)
        self.assertAlmostEqual(r["decay_constant"], math.log(2) / 10,
                               places=12)
        self.assertAlmostEqual(r["mean_lifetime"], 10 / math.log(2),
                               places=9)
        back = chemistry("decay_constant",
                         decay_constant=r["decay_constant"])
        self.assertAlmostEqual(back["half_life"], 10.0, places=9)
        with self.assertRaises(StatsError):
            chemistry("decay_time", half_life=10, fraction_remaining=1.5)

    def test_carbon14_and_first_order(self):
        self.assertAlmostEqual(
            chemistry("carbon14_age", fraction_remaining=0.5)["result"],
            5730.0)
        self.assertAlmostEqual(
            chemistry("carbon14_age", fraction_remaining=0.25)["result"],
            11460.0)
        r = chemistry("first_order_kinetics", initial_concentration=2,
                      rate_constant=0.1, time=10)
        self.assertAlmostEqual(r["result"], 2 * math.exp(-1), places=12)
        self.assertAlmostEqual(r["half_life"], math.log(2) / 0.1,
                               places=12)


class GasAndCalorimetry(unittest.TestCase):
    def test_ideal_gas(self):
        # 1 mol at 273.15 K, 101325 Pa -> 22.414 L.
        r = chemistry("ideal_gas", pressure_pa=101325, moles=1,
                      temperature_k=273.15)
        self.assertAlmostEqual(r["volume_m3"],
                               R * 273.15 / 101325, places=12)
        self.assertAlmostEqual(r["volume_l"], 22.414, places=3)
        self.assertEqual(r["solved_for"], ["volume_m3"])
        r = chemistry("ideal_gas", pressure_pa=101325, volume_m3=0.022414,
                      temperature_k=273.15)
        self.assertAlmostEqual(r["moles"], 1.0, places=3)
        r = chemistry("ideal_gas", mass_g=32, formula="O2",
                      pressure_pa=101325, temperature_k=273.15)
        self.assertAlmostEqual(r["moles"], 32 / 31.998, places=9)
        with self.assertRaises(StatsError):
            chemistry("ideal_gas", pressure_pa=101325, moles=1)
        with self.assertRaises(StatsError):
            chemistry("ideal_gas", pressure_pa=101325, volume_m3=1,
                       moles=1, temperature_k=273.15)   # inconsistent

    def test_calorimetry(self):
        r = chemistry("calorimetry", mass_g=100,
                      specific_heat_j_per_g_k=4.184, delta_t_k=10)
        self.assertAlmostEqual(r["result"], 4184.0)
        self.assertEqual(r["direction"], "absorbed")
        r = chemistry("calorimetry", mass_g=100,
                      specific_heat_j_per_g_k=4.184,
                      initial_temperature_k=300, final_temperature_k=290)
        self.assertAlmostEqual(r["result"], -4184.0)
        self.assertEqual(r["direction"], "released")


class Conventions(unittest.TestCase):
    def test_digits_rounding_unit_in_formatted(self):
        r = chemistry("molar_mass", formula="H2O", digits=2)
        self.assertIn("18.02 g/mol", r["formatted"])   # 18.015 -> 18.02
        r = chemistry("ph", ph=3, digits=1)
        self.assertIn("ph=3.0", r["formatted"])
        for kw in ({"digits": 99}, {"digits": True},
                   {"rounding": "bankers-ish"}):
            with self.assertRaises(StatsError, msg=str(kw)):
                chemistry("molar_mass", formula="H2O", **kw)

    def test_fail_loud(self):
        for op, kw in [
                ("teleport", {}),
                ("molar_mass", {}),                              # missing
                ("molar_mass", {"formula": "H2O", "color": "red"}),
                ("molar_mass", {"formula": "H2O", "digits": "two"}),
                ("dilution", {"c1": -1, "v1_l": 1, "v2_l": 2}),
                ("nernst", {"standard_potential_v": "high",
                            "electrons": 2, "reaction_quotient": 1}),
                ("ph", {"ph": float("inf")}),
                ("amount", {"moles": float("nan")}),
        ]:
            with self.assertRaises(StatsError, msg=f"{op} {kw}"):
                chemistry(op, **kw)

    def test_json_serialisable_with_formatted(self):
        outs = [
            chemistry("constants"), chemistry("element", symbol="Fe"),
            chemistry("elements", query="iron"),
            chemistry("parse_formula", formula="CuSO4·5H2O"),
            chemistry("molar_mass", formula="C6H12O6"),
            chemistry("limiting_reagent",
                      reactants=Stoichiometry.REACTANTS,
                      products=Stoichiometry.PRODUCTS),
            chemistry("balance_equation", reactants=["CH4", "O2"],
                      products=["CO2", "H2O"]),
            chemistry("weak_acid_ph", concentration_mol_per_l=0.1,
                      ka=1.8e-5),
            chemistry("equilibrium_extent", k=3, reactants=[
                {"formula": "H2",
                 "initial_concentration_mol_per_l": 1}],
                products=[{"formula": "H2O",
                           "initial_concentration_mol_per_l": 0}]),
            chemistry("nernst", standard_potential_v=1.1, electrons=2,
                      reaction_quotient=10),
            chemistry("radioactive_decay", initial_amount=100,
                      half_life=10, elapsed_time=10),
        ]
        for out in outs:
            json.dumps(out)  # must not raise
            self.assertIn("formatted", out)
            self.assertIn("unit", out)
            self.assertIn("result", out)


if __name__ == "__main__":
    unittest.main()
