#!/usr/bin/env python3
"""Known-value tests. Run: python3 -m unittest test_signal_opt -v"""
import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from signal_opt import StatsError, signal_opt as so  # noqa: E402


def sine(freq, fs, n, amp=1.0):
    return [amp * math.sin(2 * math.pi * freq * i / fs)
            for i in range(n)]


class Transform(unittest.TestCase):
    def test_dft_impulse_and_dc(self):
        r = so("dft", values=[1, 0, 0, 0])
        self.assertEqual([z["magnitude"] for z in r["result"]],
                         [1.0] * 4)
        r = so("dft", values=[1, 1, 1, 1])
        self.assertAlmostEqual(r["result"][0]["real"], 4.0)
        for z in r["result"][1:]:
            self.assertAlmostEqual(z["magnitude"], 0.0, places=12)

    def test_fft_sine_peak_and_parseval(self):
        x = sine(3, 16, 16, amp=2.0)
        r = so("fft", values=x, sample_rate=16)
        self.assertEqual(r["peak"]["index"], 3)
        self.assertAlmostEqual(r["peak"]["frequency"], 3.0)
        self.assertAlmostEqual(r["peak"]["magnitude"], 16.0, places=9)
        energy_t = sum(v * v for v in x)
        energy_f = sum(z["magnitude"] ** 2 for z in r["result"]) / 16
        self.assertAlmostEqual(energy_t, energy_f, places=9)

    def test_fft_matches_dft_odd_length(self):
        x = [1, -2, 3, 0.5, 4, -1, 2]
        a, b = so("fft", values=x)["result"], so("dft", values=x)["result"]
        for u, v in zip(a, b):
            self.assertAlmostEqual(u["real"], v["real"], places=9)
            self.assertAlmostEqual(u["imag"], v["imag"], places=9)

    def test_inverse_roundtrip(self):
        x = [1.0, 2.0, -3.0, 0.5, 4.0]
        back = so("ifft", values=so("fft", values=x)["result"])["result"]
        for u, v in zip(back, x):
            self.assertAlmostEqual(u, v, places=9)

    def test_zero_pad_and_shift(self):
        r = so("fft", values=[1, 1], n_fft=8)
        self.assertEqual(r["n"], 8)
        self.assertAlmostEqual(r["result"][0]["real"], 2.0)
        r = so("fft", values=[1, 0, 0, 0], sample_rate=4, shift=True)
        self.assertEqual(r["frequencies"], [-2.0, -1.0, 0.0, 1.0])

    def test_caps_and_bad_input(self):
        with self.assertRaises(StatsError):
            so("dft", values=[0] * 2049)
        with self.assertRaises(StatsError):
            so("fft", values=[0] * 8193)
        with self.assertRaises(StatsError):
            so("fft", values=["nope"])
        with self.assertRaises(StatsError):
            so("fft", values=[1], bogus=1)
        with self.assertRaises(StatsError):
            so("nope", values=[1])


class WindowsPsd(unittest.TestCase):
    def test_window_known_values(self):
        hann = so("window", name="hann", n=5, periodic=False)["result"]
        for u, v in zip(hann, [0, 0.5, 1, 0.5, 0]):
            self.assertAlmostEqual(u, v, places=12)
        ham = so("window", name="hamming", n=3, periodic=False)["result"]
        self.assertAlmostEqual(ham[0], 0.08, places=12)
        self.assertAlmostEqual(ham[1], 1.0, places=12)
        self.assertEqual(so("window", name="rectangular", n=4)["result"],
                         [1.0] * 4)
        for name in ("blackman", "bartlett", "kaiser", "gaussian",
                     "flattop", "tukey", "nuttall", "blackman_harris"):
            w = so("window", name=name, n=16)["result"]
            self.assertEqual(len(w), 16, name)
            self.assertAlmostEqual(max(w), 1.0, places=2, msg=name)
        with self.assertRaises(StatsError):
            so("window", name="nope", n=4)

    def test_psd_sine_power(self):
        x = sine(5, 100, 100, amp=2.0)
        r = so("psd", values=x, sample_rate=100, window=None,
               detrend="none")
        self.assertAlmostEqual(r["peak"]["frequency"], 5.0)
        # total power of amplitude-2 sine is A^2/2 = 2
        self.assertAlmostEqual(r["total_power"], 2.0, places=9)
        r = so("psd", values=x, sample_rate=100, window=None,
               detrend="none", scaling="spectrum")
        self.assertAlmostEqual(r["peak"]["psd"], 2.0, places=9)

    def test_welch_peak(self):
        x = sine(5, 100, 400)
        r = so("welch", values=x, sample_rate=100, segment_length=100)
        self.assertAlmostEqual(r["peak"]["frequency"], 5.0)
        self.assertEqual(r["segments"], 7)  # 50% overlap
        self.assertAlmostEqual(r["total_power"], 0.5, places=2)


class ConvolutionCorrelation(unittest.TestCase):
    def test_convolution_modes(self):
        self.assertEqual(so("convolution", x=[1, 2, 3],
                            y=[1, 1])["result"], [1, 3, 5, 3])
        # scipy-style centered 'same': extra sample truncated at end
        self.assertEqual(so("convolution", x=[1, 2, 3], y=[1, 1],
                            mode="same")["result"], [1, 3, 5])
        self.assertEqual(so("convolution", x=[1, 2, 3], y=[1, 1],
                            mode="valid")["result"], [3, 5])
        big_x = [1.0] * 300
        r = so("convolution", x=big_x, y=[1.0] * 300, method="fft")
        self.assertAlmostEqual(r["result"][299], 300.0, places=6)

    def test_correlation_lag_definition(self):
        r = so("correlation", x=[0, 1, 0], y=[1, 0, 0])
        self.assertEqual(r["peak"]["lag"], 1)
        self.assertEqual(r["lags"], [-2, -1, 0, 1, 2])
        # delayed copy peaks at the delay
        y = sine(2, 64, 64)
        x = [0.0] * 5 + y[:-5]
        r = so("correlation", x=x, y=y, normalize="coeff")
        self.assertEqual(r["peak"]["lag"], 5)

    def test_autocorrelation(self):
        r = so("autocorrelation", values=[1, 2, 3])
        self.assertEqual(r["lags"], [-2, -1, 0, 1, 2])
        self.assertAlmostEqual(r["result"][2], 1.0)  # coeff lag 0
        self.assertAlmostEqual(r["result"][1], 8 / 14)
        r = so("autocorrelation", values=[1, 2, 3], normalize="none")
        self.assertEqual(r["result"], [3, 8, 14, 8, 3])


class SmoothingPeaks(unittest.TestCase):
    def test_moving_average_and_median(self):
        r = so("smoothing", values=[0, 0, 9, 0, 0], window=3)
        self.assertEqual(r["result"], [0, 3, 3, 3, 0])
        r = so("smoothing", values=[1, 100, 2, 3, 4],
               method="median", window=3)
        self.assertEqual(r["result"][1], 2)
        r = so("smoothing", values=[1, 2, 3, 4], window=2,
               mode="valid")
        self.assertEqual(r["result"], [1.5, 2.5, 3.5])

    def test_exponential_and_gaussian(self):
        r = so("smoothing", values=[0, 10, 10],
               method="exponential", alpha=0.5)
        self.assertEqual(r["result"], [0, 5, 7.5])
        const = so("smoothing", values=[3.0] * 9, method="gaussian",
                   sigma=1.5)["result"]
        for v in const:
            self.assertAlmostEqual(v, 3.0, places=12)

    def test_savitzky_golay_exact_on_quadratic(self):
        x = [float(i * i) for i in range(9)]
        r = so("smoothing", values=x, method="savitzky_golay",
               window=5, polyorder=2)["result"]
        for u, v in zip(r, x):
            self.assertAlmostEqual(u, v, places=9)
        d = so("smoothing", values=x, method="savitzky_golay",
               window=5, polyorder=2, deriv=1)["result"]
        for i, v in enumerate(d):
            self.assertAlmostEqual(v, 2 * i, places=9)
        with self.assertRaises(StatsError):
            so("smoothing", values=x, method="savitzky_golay",
               window=4, polyorder=2)

    def test_peaks(self):
        r = so("peaks", values=[0, 1, 0, 2, 2, 2, 0, 1, 0])
        self.assertEqual(r["indices"], [1, 4, 7])  # plateau middle
        self.assertEqual(r["prominences"], [1, 2, 1])
        r = so("peaks", values=[0, 1, 0, 2, 0, 1, 0], prominence=1.5)
        self.assertEqual(r["indices"], [3])
        r = so("peaks", values=[0, 2, 0, 1, 0], distance=3)
        self.assertEqual(r["indices"], [1])  # taller wins
        r = so("peaks", values=[0, 1, 0, 3, 0], height=2)
        self.assertEqual(r["indices"], [3])
        self.assertEqual(so("peaks", values=[1, 2, 3])["count"], 0)


class Fir(unittest.TestCase):
    def test_lowpass_response(self):
        taps = so("fir_lowpass", num_taps=63, cutoff=10,
                  sample_rate=100)["taps"]
        self.assertAlmostEqual(sum(taps), 1.0, places=9)  # DC gain
        mag = so("frequency_response", taps=taps,
                 frequencies=[0, 5, 10, 40], sample_rate=100)["magnitude"]
        self.assertAlmostEqual(mag[0], 1.0, places=9)
        self.assertGreater(mag[1], 0.95)
        self.assertAlmostEqual(mag[2], 0.5, delta=0.05)  # -6 dB cutoff
        self.assertLess(mag[3], 0.01)

    def test_highpass_bandpass_bandstop(self):
        hp = so("fir_highpass", num_taps=63, cutoff=10,
                sample_rate=100)["taps"]
        mag = so("frequency_response", taps=hp, frequencies=[1, 45],
                 sample_rate=100)["magnitude"]
        self.assertLess(mag[0], 0.01)
        self.assertGreater(mag[1], 0.95)
        bp = so("fir_bandpass", num_taps=63, cutoff=[10, 20],
                sample_rate=100)["taps"]
        mag = so("frequency_response", taps=bp,
                 frequencies=[2, 15, 45], sample_rate=100)["magnitude"]
        self.assertLess(mag[0], 0.05)
        self.assertAlmostEqual(mag[1], 1.0, delta=0.05)
        self.assertLess(mag[2], 0.05)
        bs = so("fir_bandstop", num_taps=63, cutoff=[10, 20],
                sample_rate=100)["taps"]
        mag = so("frequency_response", taps=bs,
                 frequencies=[2, 15], sample_rate=100)["magnitude"]
        self.assertGreater(mag[0], 0.95)
        self.assertLess(mag[1], 0.05)

    def test_fir_filter_and_validation(self):
        taps = so("fir_lowpass", num_taps=31, cutoff=0.2)["taps"]
        out = so("fir_filter", values=[1.0] * 50, taps=taps)["result"]
        self.assertAlmostEqual(out[25], 1.0, places=9)
        with self.assertRaises(StatsError):
            so("fir_highpass", num_taps=32, cutoff=0.2)  # even taps
        with self.assertRaises(StatsError):
            so("fir_lowpass", num_taps=31, cutoff=60, sample_rate=100)


class Optimize(unittest.TestCase):
    def test_nelder_mead_quadratic_and_rosenbrock(self):
        r = so("nelder_mead", expression="(x0-1)^2+(x1+2)^2",
               initial=[0, 0])
        self.assertTrue(r["converged"])
        self.assertAlmostEqual(r["x"][0], 1.0, places=6)
        self.assertAlmostEqual(r["x"][1], -2.0, places=6)
        self.assertLess(r["value"], 1e-12)
        r = so("nelder_mead",
               expression="(1-x0)^2+100*(x1-x0^2)^2",
               initial=[-1, 1], max_iter=2000)
        self.assertAlmostEqual(r["x"][0], 1.0, places=4)
        self.assertAlmostEqual(r["x"][1], 1.0, places=4)

    def test_bounded(self):
        r = so("minimize_bounded", expression="(x-2)^2", initial=[0],
               bounds=[0, 1])
        self.assertAlmostEqual(r["x"][0], 1.0, places=8)
        self.assertEqual(r["active_bounds"], [0])
        r = so("nelder_mead", expression="(x0-5)^2+(x1+5)^2",
               initial=[0, 0], bounds=[[0, 1], [-1, 0]])
        self.assertAlmostEqual(r["x"][0], 1.0, places=6)
        self.assertAlmostEqual(r["x"][1], -1.0, places=6)
        with self.assertRaises(StatsError):
            so("minimize_bounded", expression="x^2", initial=[0])

    def test_gradient_methods(self):
        for method in ("bfgs", "gradient_descent",
                       "conjugate_gradient"):
            r = so(method, expression="(x0-1)^2+10*(x1+2)^2",
                   initial=[5, 5], max_iter=500)
            self.assertAlmostEqual(r["x"][0], 1.0, places=5, msg=method)
            self.assertAlmostEqual(r["x"][1], -2.0, places=5, msg=method)
            self.assertIn("projected_gradient_norm", r["diagnostics"])
        r = so("bfgs", expression="(1-x0)^2+100*(x1-x0^2)^2",
               initial=[-1, 1])
        self.assertAlmostEqual(r["x"][0], 1.0, places=5)
        self.assertAlmostEqual(r["x"][1], 1.0, places=5)

    def test_maximize_and_named_variables(self):
        r = so("maximize", expression="-(x-3)^2+7", initial=[0])
        self.assertAlmostEqual(r["x"][0], 3.0, places=6)
        self.assertAlmostEqual(r["value"], 7.0, places=9)
        r = so("minimize", expression="(a-1)^2+(b-2)^2",
               initial=[0, 0], variables=["a", "b"])
        self.assertAlmostEqual(r["x"][1], 2.0, places=6)

    def test_supplied_gradient(self):
        r = so("bfgs", expression="x^4", initial=[2],
               gradient_expression="4*x^3")
        self.assertAlmostEqual(r["x"][0], 0.0, places=5)

    def test_expression_safety_and_caps(self):
        for expr in ('__import__("os")', "x.__class__", "x[0]",
                     "open('f')", "y+1", "factorial(100000)",
                     "[x for x in y]"):
            with self.assertRaises(StatsError, msg=expr):
                so("minimize", expression=expr, initial=[0])
        with self.assertRaises(StatsError):
            so("minimize", expression="x^2", initial=[0] * 33)
        with self.assertRaises(StatsError):
            so("minimize", expression="x^2", initial=[1],
               max_evaluations=2)

    def test_diagnostics(self):
        r = so("diagnostics", expression="x0^2+2*x1^2", initial=[0, 0])
        self.assertTrue(r["stationary"])
        self.assertIn("positive_definite", r["curvature"])
        self.assertEqual(sorted(r["hessian_eigenvalues"]), [2.0, 4.0])
        r = so("diagnostics", expression="x0^2-x1^2", initial=[0, 0])
        self.assertIn("indefinite", r["curvature"])
        r = so("gradient", expression="x0*x1", initial=[3, 4])
        self.assertAlmostEqual(r["gradient"][0], 4.0, places=5)
        self.assertAlmostEqual(r["gradient"][1], 3.0, places=5)


class LeastSquares(unittest.TestCase):
    def test_exponential_fit_exact(self):
        xs = [0, 1, 2, 3, 4]
        ys = [2 * math.exp(-0.5 * x) for x in xs]
        r = so("curve_fit", expression="a*exp(b*x)", x=xs, y=ys,
               initial=[1, -0.1])
        self.assertTrue(r["converged"])
        self.assertAlmostEqual(r["params"][0], 2.0, places=8)
        self.assertAlmostEqual(r["params"][1], -0.5, places=8)
        self.assertAlmostEqual(r["r_squared"], 1.0, places=12)
        self.assertIsNotNone(r["parameter_std_errors"])
        self.assertIsNotNone(r["jacobian_condition_number"])

    def test_linear_fit_and_bounds(self):
        xs = list(range(10))
        ys = [3 * x - 2 for x in xs]
        r = so("nonlinear_least_squares", expression="p0*x+p1",
               x=xs, y=ys, initial=[0, 0])
        self.assertAlmostEqual(r["params"][0], 3.0, places=8)
        self.assertAlmostEqual(r["params"][1], -2.0, places=8)
        r = so("curve_fit", expression="a*x", x=xs, y=[5 * x for x in xs],
               initial=[1], bounds=[[0, 2]])
        self.assertAlmostEqual(r["params"][0], 2.0, places=6)

    def test_residual_expressions(self):
        r = so("nonlinear_least_squares",
               residual_expressions=["p0+p1-3", "p0-p1-1"],
               initial=[0, 0])
        self.assertAlmostEqual(r["params"][0], 2.0, places=8)
        self.assertAlmostEqual(r["params"][1], 1.0, places=8)


class LinearProgram(unittest.TestCase):
    def test_classic_max(self):
        r = so("lp", c=[3, 2], A_ub=[[1, 1], [2, 1]], b_ub=[4, 5],
               sense="maximize")
        self.assertEqual(r["status"], "optimal")
        self.assertAlmostEqual(r["x"][0], 1.0, places=9)
        self.assertAlmostEqual(r["x"][1], 3.0, places=9)
        self.assertAlmostEqual(r["value"], 9.0, places=9)
        self.assertEqual(r["active_constraints"], [0, 1])

    def test_equality_free_and_bounds(self):
        r = so("simplex", c=[1, 1], A_eq=[[1, 2]], b_eq=[4],
               sense="maximize")
        self.assertAlmostEqual(r["value"], 4.0, places=9)
        r = so("lp", c=[1], A_ub=[[1], [-1]], b_ub=[3, 5],
               bounds=[[None, None]], sense="maximize")
        self.assertAlmostEqual(r["x"][0], 3.0, places=9)
        r = so("linear_program", c=[1, 1], bounds=[[0, 2], [1, 3]],
               sense="maximize")
        self.assertEqual(r["x"], [2.0, 3.0])
        r = so("lp", c=[1, 2], constraints=[
            {"coefficients": [1, 1], "sense": ">=", "rhs": 3}])
        self.assertAlmostEqual(r["value"], 3.0, places=9)

    def test_infeasible_unbounded_degenerate(self):
        r = so("lp", c=[1], A_ub=[[1], [-1]], b_ub=[1, -2])
        self.assertEqual(r["status"], "infeasible")
        self.assertIsNone(r["x"])
        r = so("lp", c=[-1])
        self.assertEqual(r["status"], "unbounded")
        # Beale's cycling example: Bland must terminate at -0.05
        r = so("lp", c=[-0.75, 150, -0.02, 6],
               A_ub=[[0.25, -60, -0.04, 9], [0.5, -90, -0.02, 3]],
               b_ub=[0, 0],
               bounds=[[0, None], [0, None], [0, 1], [0, None]])
        self.assertEqual(r["status"], "optimal")
        self.assertAlmostEqual(r["value"], -0.05, places=9)

    def test_lp_validation(self):
        with self.assertRaises(StatsError):
            so("lp", c=[1, 2], A_ub=[[1]], b_ub=[1])
        with self.assertRaises(StatsError):
            so("lp", c=[1] * 65)


class JsonSerialisable(unittest.TestCase):
    def test_all_results_json(self):
        calls = [
            ("fft", dict(values=[1, 2, 3])),
            ("psd", dict(values=sine(1, 8, 8), sample_rate=8)),
            ("peaks", dict(values=[0, 1, 0])),
            ("fir_lowpass", dict(num_taps=15, cutoff=0.2)),
            ("nelder_mead", dict(expression="x^2", initial=[1])),
            ("lp", dict(c=[1], A_ub=[[1]], b_ub=[2],
                        sense="maximize")),
            ("diagnostics", dict(expression="x^2", initial=[1])),
        ]
        for op, kw in calls:
            json.dumps(so(op, **kw))  # must not raise


if __name__ == "__main__":
    unittest.main()
