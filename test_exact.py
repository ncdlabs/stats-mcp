#!/usr/bin/env python3
"""Known-value tests for exact.py. Run: python3 -m unittest test_exact"""
import json
import unittest

from core import StatsError
from exact import EXACT_OPS, _is_prime, _lucas_uv, exact


class TestDispatch(unittest.TestCase):
    def test_ops_listed_and_json(self):
        self.assertIn("decimal_evaluate", EXACT_OPS)
        self.assertIn("is_prime", EXACT_OPS)
        out = exact("factorial", n=10)
        self.assertEqual(out["op"], "factorial")
        json.dumps(out)

    def test_alias_and_normalisation(self):
        self.assertEqual(exact("choose", n=52, k=5)["result"], "2598960")
        self.assertEqual(exact("is-prime", n=97)["result"], True)
        self.assertEqual(exact("evaluate", expression="1+2")["result"], "3")

    def test_unknown_op_param_missing(self):
        with self.assertRaises(StatsError):
            exact("bogus_op")
        with self.assertRaises(StatsError):
            exact("factorial", n=5, bogus=1)
        with self.assertRaises(StatsError):
            exact("factorial")
        with self.assertRaises(StatsError):
            exact("factorial", n=5, value=5)  # two aliases at once

    def test_every_op_json_serialisable(self):
        calls = {
            "decimal_evaluate": dict(expression="sqrt(2)"),
            "decimal_arithmetic": dict(operation="add", a=1, b=2),
            "fraction_arithmetic": dict(operation="add", a="1/2", b="1/3"),
            "fraction": dict(value="6/8"),
            "to_decimal": dict(value="1/3"),
            "decimal_expansion": dict(value="1/6"),
            "continued_fraction": dict(value="415/93"),
            "compare": dict(a=1, b=2),
            "sum": dict(values=[1, 2]), "product": dict(values=[2, 3]),
            "mean": dict(values=[1, 2]), "minimum": dict(values=[1, 2]),
            "maximum": dict(values=[1, 2]),
            "factorial": dict(n=10), "double_factorial": dict(n=9),
            "combinations": dict(n=10, k=3),
            "permutations": dict(n=10, k=3),
            "multinomial": dict(n=6, groups=[2, 2, 2]),
            "catalan": dict(n=5), "derangements": dict(n=5),
            "fibonacci": dict(n=10), "power": dict(a=2, b=10),
            "integer_sqrt": dict(n=99),
            "integer_nth_root": dict(n=100, index=3),
            "gcd": dict(a=12, b=18), "lcm": dict(a=4, b=6),
            "extended_gcd": dict(a=240, b=46),
            "modulo": dict(a=-7, b=3), "remainder": dict(a=-7, b=3),
            "mod_pow": dict(base=2, exponent=10, modulus=1000),
            "mod_inverse": dict(a=3, modulus=11),
            "crt": dict(remainders=[2, 3], moduli=[3, 5]),
            "jacobi": dict(a=2, n=7),
            "is_prime": dict(n=97), "next_prime": dict(n=100),
            "prev_prime": dict(n=100), "prime_pi": dict(x=100),
            "prime_factorization": dict(n=360), "totient": dict(n=36),
            "simplify_radical": dict(radicand=72),
        }
        self.assertEqual(sorted(calls), EXACT_OPS)
        for op, kw in calls.items():
            out = exact(op, **kw)
            self.assertEqual(out["op"], op)
            self.assertIn("formatted", out)
            json.dumps(out)

    def test_digits_rounding_validation(self):
        with self.assertRaises(StatsError):
            exact("factorial", n=5, digits=-1)
        with self.assertRaises(StatsError):
            exact("factorial", n=5, rounding="bankers-ish")
        out = exact("decimal_evaluate", expression="2.5", digits=0)
        self.assertEqual(out["formatted"], "2")  # half-even
        out = exact("decimal_evaluate", expression="2.5", digits=0,
                    rounding="half_up")
        self.assertEqual(out["formatted"], "3")


class TestFractionDecimal(unittest.TestCase):
    def test_fraction_simplify_and_forms(self):
        out = exact("fraction", value="6/8")
        self.assertEqual(out["result"], "3/4")
        self.assertEqual(out["numerator"], "3")
        self.assertEqual(out["denominator"], "4")
        self.assertEqual(out["decimal"], "0.75")
        self.assertTrue(out["decimal_terminating"])
        self.assertEqual(exact("fraction", value="1 1/2")["result"], "3/2")
        self.assertEqual(exact("fraction", value="0.1")["result"], "1/10")
        self.assertEqual(exact("fraction", value=0.1)["result"], "1/10")
        self.assertEqual(exact("fraction", value="1.5e3")["result"], "1500")
        self.assertEqual(exact("fraction", value="-22/7")["result"], "-22/7")

    def test_fraction_max_denominator(self):
        out = exact("fraction", value="3.14159265358979",
                    max_denominator=1000)
        self.assertEqual(out["result"], "355/113")
        self.assertTrue(out["approximation"])

    def test_fraction_arithmetic(self):
        self.assertEqual(exact("fraction_arithmetic", operation="add",
                               a="1/3", b="1/6")["result"], "1/2")
        self.assertEqual(exact("fraction_arithmetic", operation="*",
                               a="2/3", b="9/4")["result"], "3/2")
        self.assertEqual(exact("fraction_arithmetic", operation="power",
                               a="2/3", b=-3)["result"], "27/8")
        self.assertEqual(exact("fraction_arithmetic", operation="modulo",
                               a=-7, b=3)["result"], "2")
        self.assertEqual(exact("fraction_arithmetic",
                               operation="reciprocal", a="4/5")["result"],
                         "5/4")
        with self.assertRaises(StatsError):
            exact("fraction_arithmetic", operation="divide", a=1, b=0)
        with self.assertRaises(StatsError):
            exact("fraction_arithmetic", operation="sqrt", a=2)

    def test_decimal_arithmetic(self):
        out = exact("decimal_arithmetic", operation="divide", a=1, b=3,
                    precision=20)
        self.assertEqual(out["result"], "0.33333333333333333333")
        out = exact("decimal_arithmetic", operation="sqrt", a=2,
                    precision=20)
        self.assertEqual(out["result"], "1.4142135623730950488")
        out = exact("decimal_arithmetic", operation="add", a="0.1", b="0.2")
        self.assertEqual(out["result"], "0.3")  # no float artefact
        out = exact("decimal_arithmetic", operation="modulo", a=-7, b=3)
        self.assertEqual(out["result"], "2")  # sign follows divisor
        out = exact("decimal_arithmetic", operation="power", a=2, b="0.5",
                    precision=20)
        self.assertEqual(out["result"], "1.4142135623730950488")
        with self.assertRaises(StatsError):
            exact("decimal_arithmetic", operation="power", a=-2, b="0.5")

    def test_to_decimal(self):
        out = exact("to_decimal", value="22/7", precision=20)
        self.assertEqual(out["result"], "3.1428571428571428571")

    def test_decimal_expansion(self):
        out = exact("decimal_expansion", value="1/7")
        self.assertEqual(out["result"], "0.(142857)")
        self.assertEqual(out["repetend"], "142857")
        out = exact("decimal_expansion", value="1/6")
        self.assertEqual(out["result"], "0.1(6)")
        self.assertEqual(out["preperiod"], "1")
        out = exact("decimal_expansion", value="3/8")
        self.assertEqual(out["result"], "0.375")
        self.assertTrue(out["terminating"])
        out = exact("decimal_expansion", value="-22/7")
        self.assertEqual(out["result"], "-3.(142857)")

    def test_continued_fraction(self):
        out = exact("continued_fraction", value="415/93")
        self.assertEqual(out["terms"], ["4", "2", "6", "7"])
        self.assertEqual(out["convergents"], ["4", "9/2", "58/13", "415/93"])
        self.assertEqual(out["formatted"], "[4; 2, 6, 7]")

    def test_compare_and_aggregates(self):
        out = exact("compare", a="1/3", b="0.34")
        self.assertEqual(out["result"], -1)
        self.assertEqual(out["relation"], "<")
        self.assertEqual(exact("compare", a="2/4", b="0.5")["result"], 0)
        self.assertEqual(exact("sum", values=["0.1", "0.2"])["result"],
                         "3/10")
        self.assertEqual(exact("product", values=["2/3", "9/4", 5])["result"],
                         "15/2")
        self.assertEqual(exact("mean", values=[1, 2, 4])["result"], "7/3")
        self.assertEqual(exact("minimum", values=["1/3", "0.34"])["result"],
                         "1/3")
        self.assertEqual(exact("maximum", values=["1/3", "0.34"])["result"],
                         "17/50")


class TestCombinatorics(unittest.TestCase):
    def test_factorial(self):
        self.assertEqual(exact("factorial", n=20)["result"],
                         "2432902008176640000")
        out = exact("factorial", n=100)
        self.assertEqual(out["digits"], 158)
        self.assertEqual(out["trailing_zeros"], 24)
        out = exact("factorial", n=1000)
        self.assertEqual(out["digits"], 2568)
        self.assertTrue(out["result"].startswith("4023872600"))
        self.assertEqual(exact("factorial", n=0)["result"], "1")
        with self.assertRaises(StatsError):
            exact("factorial", n=20001)
        with self.assertRaises(StatsError):
            exact("factorial", n=-1)
        with self.assertRaises(StatsError):
            exact("factorial", n="2.5")

    def test_double_factorial_catalan_derangements(self):
        self.assertEqual(exact("double_factorial", n=9)["result"], "945")
        self.assertEqual(exact("double_factorial", n=10)["result"], "3840")
        self.assertEqual(exact("catalan", n=10)["result"], "16796")
        self.assertEqual([exact("derangements", n=n)["result"]
                          for n in range(7)],
                         ["1", "0", "1", "2", "9", "44", "265"])

    def test_combinations_permutations_multinomial(self):
        self.assertEqual(exact("combinations", n=52, k=5)["result"],
                         "2598960")
        self.assertEqual(exact("combinations", n=100, k=50)["result"],
                         "100891344545564193334812497256")
        self.assertEqual(exact("permutations", n=10, k=3)["result"], "720")
        self.assertEqual(exact("multinomial", n=10,
                               groups=[3, 3, 4])["result"], "4200")
        out = exact("multinomial", n=10, groups=[3, 3])
        self.assertEqual(out["result"], "4200")
        self.assertEqual(out["remainder"], "4")
        self.assertEqual(out["formatted"], "10!/(3! 3! 4!) = 4200")
        with self.assertRaises(StatsError):
            exact("combinations", n=5, k=7)
        with self.assertRaises(StatsError):
            exact("multinomial", n=5, groups=[3, 3])

    def test_fibonacci_power_roots(self):
        self.assertEqual(exact("fibonacci", n=100)["result"],
                         "354224848179261915075")
        self.assertEqual(exact("fibonacci", n=0)["result"], "0")
        self.assertEqual(exact("power", a="2/3", b=-3)["result"], "27/8")
        self.assertEqual(exact("power", a=2, b=64)["result"],
                         "18446744073709551616")
        with self.assertRaises(StatsError):
            exact("power", a=10, b=100000)  # over digit cap
        out = exact("integer_sqrt", n=10 ** 30)
        self.assertEqual(out["result"], str(10 ** 15))
        self.assertTrue(out["exact"])
        out = exact("integer_sqrt", n=99)
        self.assertEqual((out["result"], out["remainder"]), ("9", "18"))
        out = exact("integer_nth_root", n=1000, index=3)
        self.assertEqual(out["result"], "10")
        self.assertTrue(out["exact"])
        out = exact("integer_nth_root", n=-100, index=3)
        self.assertEqual(out["result"], "-4")  # truncated toward zero
        with self.assertRaises(StatsError):
            exact("integer_nth_root", n=-16, index=2)


class TestModular(unittest.TestCase):
    def test_gcd_lcm_extended(self):
        self.assertEqual(exact("gcd", a=48, b=180)["result"], "12")
        self.assertEqual(exact("gcd", values=[48, 180, 72])["result"], "12")
        self.assertEqual(exact("lcm", a=21, b=6)["result"], "42")
        out = exact("extended_gcd", a=240, b=46)
        self.assertEqual(out["gcd"], "2")
        self.assertEqual(int(out["x"]) * 240 + int(out["y"]) * 46, 2)
        out = exact("extended_gcd", a=-240, b=46)
        self.assertEqual(int(out["x"]) * -240 + int(out["y"]) * 46, 2)

    def test_modulo_vs_remainder(self):
        self.assertEqual(exact("modulo", a=-7, b=3)["result"], "2")
        self.assertEqual(exact("remainder", a=-7, b=3)["result"], "-1")
        self.assertEqual(exact("modulo", a=7, b=-3)["result"], "-2")
        self.assertEqual(exact("remainder", a=7, b=-3)["result"], "1")

    def test_mod_pow_inverse(self):
        self.assertEqual(exact("mod_pow", base=4, exponent=13,
                               modulus=497)["result"], "445")
        self.assertEqual(exact("mod_pow", base=2, exponent=10,
                               modulus=1000)["result"], "24")
        self.assertEqual(exact("mod_inverse", a=3, modulus=11)["result"],
                         "4")
        # Negative exponent = inverse power: 3^-1 mod 11 = 4.
        self.assertEqual(exact("mod_pow", base=3, exponent=-1,
                               modulus=11)["result"], "4")
        with self.assertRaises(StatsError):
            exact("mod_inverse", a=6, modulus=9)
        with self.assertRaises(StatsError):
            exact("mod_pow", base=2, exponent=3, modulus=0)

    def test_crt(self):
        out = exact("crt", remainders=[2, 3, 2], moduli=[3, 5, 7])
        self.assertEqual(out["result"], "23")
        self.assertEqual(out["modulus"], "105")
        # Non-coprime but consistent: x=1 (mod 4), x=3 (mod 6) -> 9 (mod 12)
        out = exact("crt", remainders=[1, 3], moduli=[4, 6])
        self.assertEqual((out["result"], out["modulus"]), ("9", "12"))
        with self.assertRaises(StatsError):
            exact("crt", remainders=[1, 2], moduli=[4, 6])

    def test_jacobi(self):
        self.assertEqual(exact("jacobi", a=1001, n=9907)["result"], -1)
        self.assertEqual(exact("jacobi", a=2, n=7)["result"], 1)
        self.assertEqual(exact("jacobi", a=5, n=7)["result"], -1)
        self.assertEqual(exact("jacobi", a=6, n=9)["result"], 0)
        with self.assertRaises(StatsError):
            exact("jacobi", a=1, n=8)


class TestPrimality(unittest.TestCase):
    def test_small_and_edge(self):
        for n, expected in [(0, False), (1, False), (2, True), (3, True),
                            (4, False), (97, True), (100, False),
                            (-7, False)]:
            self.assertEqual(exact("is_prime", n=n)["result"], expected, n)

    def test_carmichael_and_pseudoprimes(self):
        # Carmichael numbers and strong pseudoprimes to small base sets;
        # 3825123056546413051 fools the first 9 prime bases.
        for n in [561, 1105, 1729, 41041, 825265, 2047, 1373653,
                  25326001, 3215031751, 2152302898747, 3474749660383,
                  341550071728321, 3825123056546413051]:
            self.assertFalse(exact("is_prime", n=str(n))["result"], n)

    def test_large_primes_and_determinism_label(self):
        out = exact("is_prime", n=str(2 ** 61 - 1))
        self.assertTrue(out["result"])
        self.assertTrue(out["deterministic"])  # < 2^64
        out = exact("is_prime", n=str(2 ** 127 - 1))
        self.assertTrue(out["result"])
        self.assertFalse(out["deterministic"])  # Baillie-PSW range
        self.assertIn("Baillie-PSW", out["method"])
        with self.assertRaises(StatsError):
            exact("is_prime", n="1" * 1001)  # digit cap

    def test_against_sieve(self):
        limit = 2000
        sieve = [True] * (limit + 1)
        sieve[0:2] = [False, False]
        for i in range(2, int(limit ** 0.5) + 1):
            if sieve[i]:
                for j in range(i * i, limit + 1, i):
                    sieve[j] = False
        for n in range(limit + 1):
            self.assertEqual(_is_prime(n)[0], sieve[n], n)

    def test_lucas_sequences(self):
        # U/V for (P, Q) = (1, -1) are Fibonacci/Lucas numbers.
        fib = [0, 1]
        lucas = [2, 1]
        for _ in range(30):
            fib.append(fib[-1] + fib[-2])
            lucas.append(lucas[-1] + lucas[-2])
        for k in range(1, 30):
            u, v, qk = _lucas_uv(1009, 1, -1, k)
            self.assertEqual(u, fib[k] % 1009)
            self.assertEqual(v, lucas[k] % 1009)
            self.assertEqual(qk, pow(-1, k, 1009))

    def test_next_prev_prime_pi(self):
        self.assertEqual(exact("next_prime", n=100)["result"], "101")
        self.assertEqual(exact("next_prime", n=97)["result"], "101")
        self.assertEqual(exact("prev_prime", n=100)["result"], "97")
        self.assertIsNone(exact("prev_prime", n=2)["result"])
        self.assertEqual(exact("prime_pi", x=100)["result"], 25)
        self.assertEqual(exact("prime_pi", x=1000)["result"], 168)
        self.assertEqual(exact("prime_pi", x=1)["result"], 0)

    def test_factorization(self):
        out = exact("prime_factorization", n=360)
        self.assertEqual(out["factors"], {"2": 3, "3": 2, "5": 1})
        self.assertEqual(out["result"], "2^3 * 3^2 * 5")
        self.assertEqual(out["totient"], "96")
        self.assertEqual(out["divisor_count"], "24")
        self.assertEqual(out["divisor_sum"], "1170")
        self.assertEqual(out["mobius"], 0)
        out = exact("prime_factorization", n=1000003 * 1000033)
        self.assertEqual(out["factors"],
                         {"1000003": 1, "1000033": 1})
        self.assertEqual(out["mobius"], 1)
        out = exact("prime_factorization", n=-12)
        self.assertEqual(out["result"], "-2^2 * 3")
        out = exact("prime_factorization", n=97)
        self.assertTrue(out["is_prime"])
        out = exact("prime_factorization", n=1)
        self.assertEqual(out["factors"], {})
        self.assertEqual(out["result"], "1")
        with self.assertRaises(StatsError):
            exact("prime_factorization", n=0)

    def test_totient(self):
        self.assertEqual(exact("totient", n=36)["result"], "12")
        self.assertEqual(exact("totient", n=97)["result"], "96")
        self.assertEqual(exact("totient", n=1)["result"], "1")


class TestRadical(unittest.TestCase):
    def test_simplify(self):
        out = exact("simplify_radical", radicand=72)
        self.assertEqual(out["result"], "6*sqrt(2)")
        self.assertEqual(out["coefficient"], "6")
        self.assertEqual(out["radicand"], "2")
        self.assertFalse(out["is_rational"])
        self.assertTrue(out["decimal"].startswith("8.48528137423857029"))
        self.assertEqual(exact("simplify_radical", radicand="1/2")["result"],
                         "(1/2)*sqrt(2)")
        self.assertEqual(exact("simplify_radical", radicand="8/9")["result"],
                         "(2/3)*sqrt(2)")
        self.assertEqual(exact("simplify_radical", radicand=50,
                               coefficient="1/5")["result"], "sqrt(2)")

    def test_cube_and_rational(self):
        self.assertEqual(exact("simplify_radical", radicand=-54,
                               index=3)["result"], "-3*cbrt(2)")
        self.assertEqual(exact("simplify_radical", radicand=16,
                               index=4)["result"], "2")
        out = exact("simplify_radical", radicand=144)
        self.assertEqual(out["result"], "12")
        self.assertTrue(out["is_rational"])
        self.assertEqual(exact("simplify_radical", radicand=0)["result"],
                         "0")
        with self.assertRaises(StatsError):
            exact("simplify_radical", radicand=-16)


class TestDecimalEvaluate(unittest.TestCase):
    def test_known_constants(self):
        out = exact("decimal_evaluate", expression="sqrt(2)", precision=30)
        self.assertEqual(out["result"], "1.41421356237309504880168872421")
        out = exact("decimal_evaluate", expression="pi", precision=50)
        self.assertEqual(
            out["result"],
            "3.1415926535897932384626433832795028841971693993751")
        out = exact("decimal_evaluate", expression="e", precision=30)
        self.assertEqual(out["result"], "2.71828182845904523536028747135")
        out = exact("decimal_evaluate", expression="ln(10)", precision=30)
        self.assertEqual(out["result"], "2.30258509299404568401799145468")

    def test_trig(self):
        out = exact("decimal_evaluate", expression="sin(1)", precision=40)
        self.assertEqual(
            out["result"], "0.8414709848078965066525023216302989996226")
        out = exact("decimal_evaluate", expression="cos(1)", precision=40)
        self.assertEqual(
            out["result"], "0.5403023058681397174009366074429766037323")
        out = exact("decimal_evaluate", expression="atan(1)", precision=40)
        self.assertEqual(
            out["result"], "0.7853981633974483096156608458198757210493")
        out = exact("decimal_evaluate", expression="sin(pi/6)",
                    precision=30)
        self.assertTrue(out["result"].startswith("0.50000000000000000000"))
        out = exact("decimal_evaluate", expression="asin(0.5)",
                    precision=30)
        self.assertTrue(out["result"].startswith("0.52359877559829887307"))
        out = exact("decimal_evaluate", expression="tanh(1)", precision=30)
        self.assertTrue(out["result"].startswith("0.76159415595576488811"))

    def test_exact_rational_side_channel(self):
        out = exact("decimal_evaluate", expression="0.1 + 0.2")
        self.assertEqual(out["result"], "0.3")
        self.assertEqual(out["exact_fraction"], "3/10")
        out = exact("decimal_evaluate", expression="1/3", precision=10)
        self.assertEqual(out["result"], "0.3333333333")
        self.assertEqual(out["exact_fraction"], "1/3")
        out = exact("decimal_evaluate", expression="sqrt(2)")
        self.assertNotIn("exact_fraction", out)
        out = exact("decimal_evaluate", expression="sqrt(4/9)")
        self.assertEqual(out["exact_fraction"], "2/3")

    def test_literal_digits_preserved(self):
        # Parsed from source text, not via float: every digit survives.
        out = exact("decimal_evaluate",
                    expression="0.123456789012345678901234567890 + 0",
                    precision=40)
        self.assertEqual(out["result"],
                         "0.123456789012345678901234567890")

    def test_variables_and_functions(self):
        out = exact("decimal_evaluate", expression="x*2 + y",
                    variables={"x": "1/3", "y": "0.5"}, precision=20)
        self.assertEqual(out["exact_fraction"], "7/6")
        self.assertTrue(out["result"].startswith("1.1666666666666666667"))
        self.assertEqual(exact("decimal_evaluate",
                               expression="factorial(20)")["result"],
                         "2432902008176640000")
        self.assertEqual(exact("decimal_evaluate",
                               expression="gcd(48, 180)")["result"], "12")
        self.assertEqual(exact("decimal_evaluate",
                               expression="comb(52, 5)")["result"], "2598960")
        self.assertEqual(exact("decimal_evaluate",
                               expression="hypot(3, 4)")["result"], "5")
        self.assertEqual(exact("decimal_evaluate",
                               expression="2^10")["result"], "1024")
        self.assertEqual(exact("decimal_evaluate",
                               expression="-7 % 3")["result"], "2")
        self.assertEqual(exact("decimal_evaluate",
                               expression="floor(-1.5)")["result"], "-2")
        self.assertEqual(exact("decimal_evaluate",
                               expression="log2(1024)")["result"], "10")
        self.assertEqual(exact("decimal_evaluate",
                               expression="cbrt(-8)", precision=10)["result"],
                         "-2.000000000")

    def test_disallowed_and_errors(self):
        for expr in ["__import__('os')", "x.__class__", "[1,2][0]",
                     "unknown_fn(1)", "y + 1", "'string'", "1 if True else 2",
                     "lambda x: x", "sin(1, 2)", "sqrt()", "1/0",
                     "sqrt(-1)", "ln(0)", "asin(2)", "factorial(-1)",
                     "2 ** 1000000", "sin(2000000)"]:
            with self.assertRaises(StatsError, msg=expr):
                exact("decimal_evaluate", expression=expr)
        with self.assertRaises(StatsError):
            exact("decimal_evaluate", expression="1+1", precision=2001)
        with self.assertRaises(StatsError):
            exact("decimal_evaluate", expression="1+" * 1001 + "1")
        with self.assertRaises(StatsError):
            exact("decimal_evaluate", expression="x",
                  variables={"not a name": 1})
        with self.assertRaises(StatsError):  # work budget at high precision
            exact("decimal_evaluate",
                  expression="+".join(["sin(1)"] * 10), precision=2000)

    def test_power_digit_cap_counts_numerator_and_denominator(self):
        # Value is near 1, but the exact numerator/denominator of the
        # power would have ~4*10^8 digits; must be rejected up front.
        base = f"{10 ** 4000}/{10 ** 4000 - 1}"
        with self.assertRaises(StatsError):
            exact("power", a=base, b=100000)
        # ...while a genuinely 30103-digit result is allowed.
        out = exact("power", a=2, b=100000)
        self.assertEqual(out["digits"] if "digits" in out
                         else len(out["result"]), 30103)


if __name__ == "__main__":
    unittest.main()
