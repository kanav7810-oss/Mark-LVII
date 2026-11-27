import unittest
from array import array

from core.wake_word import ClapGate


def clap_frame(peak=1600, samples=1024):
    values = [0] * samples
    values[samples // 2] = peak
    return array("h", values)


def steady_noise(level=12000, samples=1024):
    return array("h", [level] * samples)


class ClapGateTests(unittest.TestCase):
    def test_two_distinct_claps_arm_local_wake(self):
        gate = ClapGate()
        self.assertEqual(gate.feed(clap_frame(), 1.0), "first")
        self.assertFalse(gate.armed(1.1))
        self.assertEqual(gate.feed(clap_frame(), 1.5), "armed")
        self.assertTrue(gate.armed(1.5))
        self.assertFalse(gate.armed(8.6))

    def test_clap_pair_accepts_fast_and_slow_natural_timing(self):
        for gap in (0.14, 0.5, 1.45):
            gate = ClapGate()
            gate.feed(clap_frame(), 1.0)
            self.assertEqual(gate.feed(clap_frame(), 1.0 + gap), "armed")

    def test_sustained_noise_and_single_clap_do_not_arm(self):
        gate = ClapGate()
        self.assertIsNone(gate.feed(steady_noise(), 1.0))
        self.assertEqual(gate.feed(clap_frame(), 1.5), "first")
        self.assertFalse(gate.armed(2.0))

    def test_duplicate_peak_in_same_clap_is_debounced(self):
        gate = ClapGate()
        self.assertEqual(gate.feed(clap_frame(), 1.0), "first")
        self.assertIsNone(gate.feed(clap_frame(), 1.08))
        self.assertFalse(gate.armed(1.08))

    def test_two_claps_do_not_require_high_microphone_gain(self):
        gate = ClapGate()
        self.assertEqual(gate.feed(clap_frame(peak=1800), 1.0), "first")
        self.assertEqual(gate.feed(clap_frame(peak=1800), 1.4), "armed")


if __name__ == "__main__":
    unittest.main()
