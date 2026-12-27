#!/usr/bin/env python3
"""Known-value tests for compsci.py. Run: python3 -m unittest test_compsci"""
import json
import math
import unittest

from compsci import COMPSCI_OPS, compsci
from core import StatsError


class TestBigO(unittest.TestCase):
    def test_table_n10(self):
        out = compsci("big_o_table", n=10)
        t = out["table"]
        self.assertAlmostEqual(t["log_n"], math.log2(10))
        self.assertAlmostEqual(t["n"], 10)
        self.assertAlmostEqual(t["n_log_n"], 10 * math.log2(10))
        self.assertAlmostEqual(t["n_squared"], 100)
        self.assertAlmostEqual(t["2^n"], 1024)
        self.assertAlmostEqual(t["n_factorial"], 3628800)
        self.assertEqual(out["exact_factorial"], 3628800)
        json.dumps(out)

    def test_table_huge_no_overflow(self):
        out = compsci("big_o_table", n=2000)
        self.assertIsNone(out["table"]["2^n"])
        self.assertAlmostEqual(out["log10"]["2^n"], 2000 * math.log10(2))
        json.dumps(out)

    def test_compare(self):
        out = compsci("big_o_compare", n=10, f="n_squared", g="n")
        self.assertAlmostEqual(out["ratio_f_over_g"], 10)
        self.assertEqual(out["smaller_at_n"], "n")
        self.assertEqual(out["asymptotically_smaller"], "n")

    def test_crossover_n_vs_nlogn(self):
        out = compsci("big_o_crossover", f="n", g="n_log_n")
        self.assertAlmostEqual(out["crossover_n"], 2.0, places=6)
        self.assertTrue(out["approximation"])

    def test_crossover_none_and_identical(self):
        out = compsci("big_o_crossover", f="n", g="2^n")
        self.assertIsNone(out["crossover_n"])
        with self.assertRaises(StatsError):
            compsci("big_o_crossover", f="n", g="n")
        with self.assertRaises(StatsError):
            compsci("big_o_table", n=0)
        with self.assertRaises(StatsError):
            compsci("big_o_compare", n=10, f="bogus", g="n")


class TestBaseAndData(unittest.TestCase):
    def test_decimal_to_bases(self):
        out = compsci("base_convert", value=255, to_base=16)
        self.assertEqual(out["result"], "ff")
        self.assertEqual(out["binary"], "11111111")
        self.assertEqual(out["octal"], "377")
        self.assertEqual(out["decimal"], 255)

    def test_hex_and_binary_to_decimal(self):
        self.assertEqual(compsci("base_convert", value="ff", from_base=16,
                                 to_base=10)["result"], "255")
        self.assertEqual(compsci("base_convert", value="0b1010", from_base=2,
                                 to_base=10)["result"], "10")
        self.assertEqual(compsci("base_convert", value=-10, to_base=2)
                         ["result"], "-1010")

    def test_fractional(self):
        out = compsci("base_convert", value="0.5", from_base=10, to_base=2)
        self.assertEqual(out["result"], "0.1")
        self.assertTrue(out["terminated"])
        out = compsci("base_convert", value="0.1", from_base=10, to_base=2,
                      frac_digits=8)
        self.assertEqual(out["result"], "0.00011001")
        self.assertFalse(out["terminated"])
        self.assertIn("approximate", out["formatted"])

    def test_base_errors(self):
        with self.assertRaises(StatsError):  # digit 2 invalid in binary
            compsci("base_convert", value="102", from_base=2, to_base=10)
        with self.assertRaises(StatsError):
            compsci("base_convert", value=255, from_base=16, to_base=10)
        with self.assertRaises(StatsError):
            compsci("base_convert", value=10, to_base=37)

    def test_bits_bytes(self):
        self.assertEqual(compsci("bits_bytes", value=8, from_unit="bit",
                                 to_unit="byte")["result"], 1)
        self.assertEqual(compsci("bits_bytes", value=1, from_unit="KiB",
                                 to_unit="byte")["result"], 1024)
        self.assertEqual(compsci("bits_bytes", value=1, from_unit="KB",
                                 to_unit="byte")["result"], 1000)
        self.assertEqual(compsci("bits_bytes", value=1, from_unit="GB",
                                 to_unit="Mbit")["result"], 8000)
        with self.assertRaises(StatsError):
            compsci("bits_bytes", value=1, from_unit="furlong",
                    to_unit="byte")


class TestEntropyCollision(unittest.TestCase):
    def test_fair_coin_one_bit(self):
        out = compsci("entropy", probabilities=[0.5, 0.5])
        self.assertAlmostEqual(out["result"], 1.0)
        self.assertEqual(out["unit"], "bits")

    def test_entropy_counts_and_biased(self):
        self.assertAlmostEqual(
            compsci("entropy", counts=[50, 50])["result"], 1.0)
        # H(0.9, 0.1) = 0.4689955935892812 bits
        self.assertAlmostEqual(
            compsci("entropy", probabilities=[0.9, 0.1])["result"],
            0.4689955935892812)
        self.assertAlmostEqual(
            compsci("entropy", probabilities=[0.25] * 4)["result"], 2.0)
        self.assertAlmostEqual(
            compsci("entropy", probabilities=[1.0, 0.0])["result"], 0.0)

    def test_entropy_errors(self):
        with self.assertRaises(StatsError):  # does not sum to 1
            compsci("entropy", probabilities=[0.5, 0.4])
        with self.assertRaises(StatsError):
            compsci("entropy", probabilities=[0.5, 0.5], counts=[1, 1])

    def test_text_entropy_and_bits_needed(self):
        self.assertAlmostEqual(compsci("text_entropy", text="ab")["result"],
                               1.0)
        self.assertAlmostEqual(compsci("text_entropy", text="aaaa")["result"],
                               0.0)
        self.assertEqual(compsci("bits_needed", states=256)["result"], 8)
        self.assertEqual(compsci("bits_needed", states=255)["result"], 8)
        self.assertEqual(compsci("bits_needed", states=1)["result"], 0)

    def test_birthday_23(self):
        out = compsci("birthday", n=23)
        self.assertAlmostEqual(out["probability_exact"],
                               0.5072972343239854, places=12)
        self.assertAlmostEqual(out["result"], 0.507, places=3)
        self.assertAlmostEqual(out["probability_approx"],
                               1 - math.exp(-23 * 22 / 2 / 365))
        self.assertEqual(compsci("birthday", n=366)["result"], 1.0)
        self.assertEqual(compsci("birthday", n=1)["result"], 0.0)

    def test_hash_collision(self):
        out = compsci("hash_collision", n=65536, bits=32)
        # ~1 - exp(-0.5) = 0.3935
        self.assertAlmostEqual(out["result"], 0.3935, places=3)
        big = compsci("hash_collision", n=10 ** 6, bits=256)
        self.assertGreater(big["result"], 0)
        self.assertLess(big["result"], 1e-60)
        with self.assertRaises(StatsError):
            compsci("hash_collision", n=10)


class TestPerformanceQueues(unittest.TestCase):
    def test_amdahl(self):
        out = compsci("amdahl", parallel_fraction=0.9, processors=10)
        self.assertAlmostEqual(out["result"], 1 / (0.1 + 0.09))
        self.assertAlmostEqual(out["result"], 5.2631578947368425)
        self.assertAlmostEqual(out["max_speedup"], 10.0)
        self.assertAlmostEqual(
            compsci("amdahl", parallel_percent=90, processors=10)["result"],
            out["result"])
        with self.assertRaises(StatsError):
            compsci("amdahl", parallel_fraction=90, processors=10)

    def test_gustafson(self):
        self.assertAlmostEqual(
            compsci("gustafson", parallel_fraction=0.9, processors=10)
            ["result"], 9.1)

    def test_littles_law_each_var(self):
        self.assertAlmostEqual(
            compsci("littles_law", arrival_rate=10, W=2)["L"], 20)
        self.assertAlmostEqual(
            compsci("littles_law", L=20, W=2)["arrival_rate"], 10)
        self.assertAlmostEqual(
            compsci("littles_law", L=20, arrival_rate=10)["W"], 2)
        with self.assertRaises(StatsError):
            compsci("littles_law", L=20, arrival_rate=10, W=2)
        with self.assertRaises(StatsError):
            compsci("littles_law", L=20)

    def test_mm1(self):
        # lambda=8, mu=10: rho=.8, L=4, Lq=3.2, W=.5, Wq=.4
        out = compsci("mm1_queue", arrival_rate=8, service_rate=10)
        self.assertAlmostEqual(out["rho"], 0.8)
        self.assertAlmostEqual(out["L"], 4.0)
        self.assertAlmostEqual(out["Lq"], 3.2)
        self.assertAlmostEqual(out["W"], 0.5)
        self.assertAlmostEqual(out["Wq"], 0.4)
        # Little's law consistency: L = lambda * W, Lq = lambda * Wq
        self.assertAlmostEqual(out["L"], 8 * out["W"])
        self.assertAlmostEqual(out["Lq"], 8 * out["Wq"])

    def test_mm1_unstable(self):
        with self.assertRaises(StatsError):
            compsci("mm1_queue", arrival_rate=10, service_rate=10)
        with self.assertRaises(StatsError):
            compsci("mm1_queue", arrival_rate=11, service_rate=10)


class TestNetwork(unittest.TestCase):
    def test_transfer_and_serialization(self):
        # 1 MB over 8 Mbps: 8e6 bits / 8e6 bps = 1 s, + 50 ms latency
        out = compsci("transfer_time", size_MB=1, bandwidth_mbps=8,
                      latency_ms=50)
        self.assertAlmostEqual(out["serialization_time_s"], 1.0)
        self.assertAlmostEqual(out["result"], 1.05)
        self.assertAlmostEqual(
            compsci("serialization_delay", size_bytes=1500,
                    bandwidth_mbps=100)["result"], 1500 * 8 / 1e8)

    def test_bdp_and_throughput(self):
        out = compsci("bandwidth_delay_product", bandwidth_mbps=100,
                      rtt_ms=50)
        self.assertAlmostEqual(out["result"], 5e6)  # bits
        self.assertAlmostEqual(out["bandwidth_delay_product_bytes"], 625000)
        # 64 KiB window, 50 ms RTT -> ~10.49 Mbps cap
        out = compsci("throughput", window_bytes=65536, rtt_ms=50)
        self.assertAlmostEqual(out["throughput_bps"], 65536 * 8 / 0.05)
        out = compsci("throughput", size_MB=10, time_s=2)
        self.assertAlmostEqual(out["throughput_mbps"], 40.0)
        with self.assertRaises(StatsError):
            compsci("transfer_time", size_bytes=10)  # no bandwidth


class TestRaidChecksumCodes(unittest.TestCase):
    def test_raid_levels(self):
        self.assertEqual(compsci("raid", level=5, disks=4, disk_size=2)
                         ["usable_capacity"], 6)
        self.assertEqual(compsci("raid", level=5, disks=4, disk_size=2)
                         ["fault_tolerance_disks"], 1)
        self.assertEqual(compsci("raid", level=6, disks=5, disk_size=2)
                         ["usable_capacity"], 6)
        self.assertEqual(compsci("raid", level=6, disks=5, disk_size=2)
                         ["fault_tolerance_disks"], 2)
        self.assertEqual(compsci("raid", level=0, disks=3, disk_size=2)
                         ["usable_capacity"], 6)
        self.assertEqual(compsci("raid", level=1, disks=2, disk_size=2)
                         ["usable_capacity"], 2)
        out = compsci("raid", level="RAID10", disks=6, disk_size=2)
        self.assertEqual(out["usable_capacity"], 6)
        self.assertAlmostEqual(out["efficiency"], 0.5)

    def test_raid_errors(self):
        with self.assertRaises(StatsError):
            compsci("raid", level=5, disks=2, disk_size=2)
        with self.assertRaises(StatsError):
            compsci("raid", level=10, disks=5, disk_size=2)
        with self.assertRaises(StatsError):
            compsci("raid", level=3, disks=4, disk_size=2)

    def test_checksum_and_crc32(self):
        out = compsci("checksum", text="abc")  # 97+98+99=294, 294%256=38
        self.assertEqual(out["result"], 38)
        self.assertEqual(out["xor_checksum"], 97 ^ 98 ^ 99)
        # Standard CRC-32 check value for "123456789"
        out = compsci("crc32", text="123456789")
        self.assertEqual(out["result"], 0xCBF43926)
        self.assertEqual(out["crc32_hex"], "cbf43926")
        with self.assertRaises(StatsError):
            compsci("checksum", values=[256])

    def test_hamming(self):
        self.assertEqual(compsci("hamming_distance", a="karolin",
                                 b="kathrin")["result"], 3)
        self.assertEqual(compsci("hamming_distance", a=0b1010, b=0b1001)
                         ["result"], 2)
        with self.assertRaises(StatsError):
            compsci("hamming_distance", a="abc", b="ab")
        out = compsci("hamming_parity", data_bits=4)  # Hamming(7,4)
        self.assertEqual(out["parity_bits"], 3)
        self.assertEqual(out["total_bits"], 7)
        self.assertEqual(out["secded_total_bits"], 8)
        self.assertIn("Hamming(7,4)", out["note"])
        self.assertEqual(compsci("hamming_parity", data_bits=11)
                         ["parity_bits"], 4)  # Hamming(15,11)
        self.assertEqual(compsci("hamming_parity", data_bits=1)
                         ["parity_bits"], 2)


class TestSubnetFloat(unittest.TestCase):
    def test_subnet_24(self):
        out = compsci("subnet", cidr="192.168.1.10/24")
        self.assertEqual(out["usable_hosts"], 254)
        self.assertEqual(out["network"], "192.168.1.0")
        self.assertEqual(out["broadcast"], "192.168.1.255")
        self.assertEqual(out["first_host"], "192.168.1.1")
        self.assertEqual(out["last_host"], "192.168.1.254")
        self.assertEqual(out["netmask"], "255.255.255.0")

    def test_subnet_variants(self):
        out = compsci("subnet", ip="10.0.0.5", prefix=8)
        self.assertEqual(out["usable_hosts"], 2 ** 24 - 2)
        self.assertEqual(compsci("subnet", cidr="192.168.1.0/31")
                         ["usable_hosts"], 2)
        self.assertEqual(compsci("subnet", cidr="192.168.1.7/32")
                         ["usable_hosts"], 1)
        out = compsci("subnet", cidr="2001:db8::1/64")
        self.assertEqual(out["usable_hosts"], 2 ** 64)
        self.assertIsNone(out["broadcast"])
        with self.assertRaises(StatsError):
            compsci("subnet", cidr="999.1.1.1/24")
        with self.assertRaises(StatsError):
            compsci("subnet", ip="192.168.1.1", prefix=33)

    def test_float_epsilon(self):
        out = compsci("float_epsilon", precision=64)
        self.assertEqual(out["result"], 2.0 ** -52)
        self.assertEqual(out["machine_epsilon"], 2.220446049250313e-16)
        self.assertEqual(compsci("float_epsilon", precision="float32")
                         ["result"], 2.0 ** -23)
        self.assertEqual(compsci("float_epsilon", precision=32)
                         ["unit_roundoff"], 2.0 ** -24)
        with self.assertRaises(StatsError):
            compsci("float_epsilon", precision=128)

    def test_ulp(self):
        self.assertEqual(compsci("ulp", value=1.0)["result"], 2.0 ** -52)
        self.assertEqual(compsci("ulp", value=2.0)["result"], 2.0 ** -51)
        self.assertEqual(compsci("ulp", value=1.0, precision=32)["result"],
                         2.0 ** -23)
        self.assertEqual(compsci("ulp", value=0.0)["result"], 5e-324)


class TestCombinatoricsGraph(unittest.TestCase):
    def test_comb_perm(self):
        self.assertEqual(compsci("combinations", n=10, k=3)["result"], 120)
        self.assertEqual(compsci("permutations", n=10, k=3)["result"], 720)
        self.assertEqual(compsci("combinations", n=5, k=3, repetition=True)
                         ["result"], 35)  # C(7,3)
        self.assertEqual(compsci("permutations", n=5, k=3, repetition=True)
                         ["result"], 125)
        with self.assertRaises(StatsError):
            compsci("combinations", n=3, k=5)

    def test_stirling(self):
        out = compsci("stirling", n=10)
        self.assertEqual(out["exact_factorial"], 3628800)
        self.assertLess(out["relative_error"], 0.01)
        self.assertIn("approximation", out["formatted"])
        big = compsci("stirling", n=1000)
        self.assertIsNone(big["result"])
        self.assertAlmostEqual(big["log10_approx"], 2567.6, delta=0.1)

    def test_graph_basics(self):
        self.assertEqual(compsci("complete_graph", n=5)["edges"], 10)
        out = compsci("degree_sum", degrees=[2, 2, 2, 2])
        self.assertEqual(out["degree_sum"], 8)
        self.assertEqual(out["edges"], 4)
        with self.assertRaises(StatsError):  # odd degree sum
            compsci("degree_sum", degrees=[1, 1, 1])
        self.assertEqual(compsci("tree_edges", n=7)["result"], 6)
        self.assertTrue(compsci("tree_edges", n=7, edges=6)["could_be_tree"])
        out = compsci("graph_density", n=5, edges=5)
        self.assertAlmostEqual(out["density"], 0.5)
        with self.assertRaises(StatsError):
            compsci("graph_density", n=5, edges=11)


class TestSearchSortCacheAvailability(unittest.TestCase):
    def test_search(self):
        out = compsci("binary_search", n=1024)
        self.assertEqual(out["result"], 10)  # ceil(log2 1024)
        self.assertEqual(out["worst_case_comparisons"], 11)
        self.assertEqual(compsci("binary_search", n=1000)["result"], 10)
        out = compsci("linear_search", n=100)
        self.assertAlmostEqual(out["average_comparisons"], 50.5)
        self.assertEqual(out["worst_case"], 100)

    def test_sort_comparisons(self):
        out = compsci("sort_comparisons", n=1024, algorithm="mergesort")
        self.assertAlmostEqual(out["average_comparisons_approx"], 10240)
        self.assertTrue(out["approximation"])
        out = compsci("sort_comparisons", n=100, algorithm="quicksort")
        # expected ~ 2*101*H_100 - 400 = 647.85...
        h100 = sum(1 / i for i in range(1, 101))
        self.assertAlmostEqual(out["average_comparisons_approx"],
                               2 * 101 * h100 - 400)
        self.assertAlmostEqual(out["worst_case_comparisons_approx"], 4950)
        self.assertAlmostEqual(
            compsci("sort_comparisons", n=10, algorithm="bubble")
            ["average_comparisons_approx"], 45)
        with self.assertRaises(StatsError):
            compsci("sort_comparisons", n=10, algorithm="bogosort")

    def test_cache(self):
        out = compsci("amat", hit_time=1, miss_rate=0.05, miss_penalty=100)
        self.assertAlmostEqual(out["result"], 6.0)
        self.assertAlmostEqual(
            compsci("amat", hit_time=1, hit_rate=0.95, miss_penalty=100)
            ["result"], 6.0)
        out = compsci("hit_rate", hits=95, misses=5)
        self.assertAlmostEqual(out["hit_rate"], 0.95)
        self.assertAlmostEqual(out["miss_rate"], 0.05)
        with self.assertRaises(StatsError):
            compsci("hit_rate", hits=0, misses=0)

    def test_availability_nines(self):
        out = compsci("availability", nines=3)  # 99.9%
        self.assertAlmostEqual(out["availability_percent"], 99.9)
        # 0.1% of 365 days = 8.76 h/year, 43.8 min/month
        self.assertAlmostEqual(out["downtime_per_year"]["hours"], 8.76)
        self.assertAlmostEqual(out["downtime_per_month"]["minutes"], 43.8)
        out = compsci("availability", nines=5)  # 99.999%
        self.assertAlmostEqual(out["downtime_per_year"]["minutes"], 5.256)
        self.assertAlmostEqual(
            compsci("availability", percent=99.9)
            ["downtime_per_year"]["hours"], 8.76)
        with self.assertRaises(StatsError):
            compsci("availability", nines=99.9)


class TestDispatch(unittest.TestCase):
    def test_unknown_op_and_param_fail_loud(self):
        with self.assertRaises(StatsError):
            compsci("bogus_op", n=1)
        with self.assertRaises(StatsError):
            compsci("entropy", probabilities=[0.5, 0.5], bogus=1)
        with self.assertRaises(StatsError):
            compsci("amdahl", parallel_fraction=0.9, processors=10,
                    digits=99)
        with self.assertRaises(StatsError):
            compsci("amdahl", parallel_fraction=0.9, processors=10,
                    rounding="bogus")

    def test_digits_rounding_and_json(self):
        out = compsci("amdahl", parallel_fraction=0.9, processors=10,
                      digits=2)
        self.assertIn("5.26", out["formatted"])
        for op in COMPSCI_OPS:
            self.assertIsInstance(op, str)
        self.assertGreaterEqual(len(COMPSCI_OPS), 35)
        json.dumps(compsci("subnet", cidr="192.168.1.0/24"))


if __name__ == "__main__":
    unittest.main()
