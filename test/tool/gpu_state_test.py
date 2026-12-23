"""tool/seeml/gpu_state.py: the GPU clock meter never raises — unavailable
with a reason where IOReport is missing, a reading of the active states and
their clock where it is — and its parsers read what macOS prints."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tool"))

from seeml import gpu_state  # noqa: E402

# The M5's table (ioreg voltage-states9, 2026-12-11): P0 off, P1 338 MHz ..
# P13 1620 MHz, each entry (Hz, mV) little-endian.
M5_MHZ = (0, 338, 486, 636, 796, 888, 988, 1084, 1182, 1278, 1374, 1470,
          1578, 1620)


def ioreg_text(mhz=M5_MHZ, key=gpu_state.FREQUENCY_KEY):
    raw = b"".join(struct.pack("<II", f * 1000000, 600 + i)
                   for i, f in enumerate(mhz))
    return (f'    | |   "voltage-states5" = <0102>\n'
            f'    | |   "{key}" = <{raw.hex()}>\n')


class ParserTest(unittest.TestCase):
    def test_the_frequency_table_is_read_per_state(self):
        self.assertEqual(gpu_state.parse_frequencies(ioreg_text()),
                         [float(f) for f in M5_MHZ])
        self.assertIsNone(gpu_state.parse_frequencies("no table here"))
        self.assertIsNone(gpu_state.parse_frequencies(
            f'"{gpu_state.FREQUENCY_KEY}" = <0102030405>'))  # not (u32, u32)
        self.assertIsNone(gpu_state.parse_frequencies(ioreg_text(mhz=(0,))))

    def test_the_power_state_is_read_from_pmset(self):
        settings = "System-wide power settings:\n lowpowermode         1\n"
        on_battery = "Now drawing from 'Battery Power'\n -InternalBattery-0\t52%\n"
        on_ac = "Now drawing from 'AC Power'\n"
        self.assertEqual(gpu_state.parse_power(settings, on_battery),
                         {"low_power_mode": True, "source": "Battery"})
        self.assertEqual(gpu_state.parse_power(" lowpowermode 0\n", on_ac),
                         {"low_power_mode": False, "source": "AC"})
        self.assertEqual(gpu_state.parse_power("", ""),
                         {"low_power_mode": None, "source": None})


class ProbeTest(unittest.TestCase):
    def test_a_registry_byte_that_is_not_utf8_cannot_fail_the_probe(self):
        # `ioreg -l` prints registry properties as they are. On 2026-12-21 one
        # held 0xE4, the strict decode raised through GpuStateMeter.stop()
        # after the measured run had finished, and the row was lost. A real
        # child process, so the decoding under test is the one a run uses.
        printed = b'    | |   "product-name" = "caf\xe4"\n' + ioreg_text().encode()
        text = gpu_state._run([sys.executable, "-c",
                               "import sys; sys.stdout.buffer.write(%r)" % printed])
        self.assertIn("\ufffd", text)  # the stray byte, replaced, not raised
        self.assertEqual(gpu_state.parse_frequencies(text),
                         [float(f) for f in M5_MHZ])

    def test_a_command_that_cannot_be_run_reads_as_nothing(self):
        self.assertEqual(gpu_state._run(["/no/such/seeml-probe"]), "")


class SummaryTest(unittest.TestCase):
    def test_the_active_states_give_the_mean_clock(self):
        # Half the window idle; of the active half, 3/4 at P8, 1/4 at P13.
        res = [("OFF", 100), ("IDLE", 300), ("DOWN", 0), ("P1", 0),
               ("P8", 300), ("P13", 100)]
        out = gpu_state.summarize(res, [float(f) for f in M5_MHZ])
        self.assertAlmostEqual(out["active_fraction"], 0.5)
        self.assertEqual(out["states"], {"P8": 0.75, "P13": 0.25})
        self.assertAlmostEqual(out["mean_active_state"], 9.25)
        self.assertAlmostEqual(out["mean_active_mhz"], 0.75 * 1182 + 0.25 * 1620)
        self.assertEqual(out["peak_mhz"], 1620.0)
        self.assertAlmostEqual(out["clock_fraction"],
                               (0.75 * 1182 + 0.25 * 1620) / 1620)

    def test_a_table_that_does_not_cover_the_states_gives_no_clock(self):
        out = gpu_state.summarize([("P15", 10)], [float(f) for f in M5_MHZ])
        self.assertEqual(out["mean_active_state"], 15.0)
        self.assertIsNone(out["mean_active_mhz"])
        self.assertIsNone(gpu_state.summarize([("P3", 1)], None)["mean_active_mhz"])
        # A state not named Pk: shares, no mean.
        out = gpu_state.summarize([("TURBO", 5)], None)
        self.assertEqual(out["states"], {"TURBO": 1.0})
        self.assertIsNone(out["mean_active_state"])
        self.assertIsNone(gpu_state.summarize([], None)["active_fraction"])

    def test_runs_merge_by_median_and_a_line_says_the_cap(self):
        power = {"low_power_mode": True, "source": "Battery"}
        runs = [{"available": True, "active_fraction": a, "mean_active_state": 8.0,
                 "mean_active_mhz": m, "peak_mhz": 1620.0, "clock_fraction": m / 1620,
                 "power": power} for a, m in ((0.8, 1100.0), (0.9, 1200.0),
                                               (0.7, 1300.0))]
        merged = gpu_state.merge(runs + [{"available": False, "reason": "x"}])
        self.assertTrue(merged["available"])
        self.assertEqual(merged["runs"], 4)
        self.assertEqual(merged["mean_active_mhz"], 1200.0)
        self.assertEqual(merged["active_fraction"], 0.8)
        self.assertEqual(merged["power"], power)
        self.assertEqual(
            gpu_state.describe(merged),
            "GPU at 1200 of 1620 MHz (74 % of peak) while active, active 80 % of "
            "the window; on battery, Low Power Mode on")
        nothing = gpu_state.merge([{"available": False, "reason": "no IOReport"}])
        self.assertEqual(nothing, {"available": False, "reason": "no IOReport",
                                   "runs": 1})
        self.assertIsNone(gpu_state.describe(nothing))

    def test_a_reading_with_no_numbered_state_is_still_described(self):
        # States the OS does not name Pk give shares and no mean state: an
        # available reading with neither a clock nor a state to print.
        reading = {"available": True, **gpu_state.summarize([("TURBO", 5)], None),
                   "power": {"low_power_mode": False, "source": "AC"}}
        self.assertIsNone(reading["mean_active_state"])
        self.assertEqual(gpu_state.describe(reading),
                         "GPU clock unknown while active, active 100 % of the "
                         "window; on AC power")


class MeterTest(unittest.TestCase):
    KEYS = ("available", "reason", "active_fraction", "states",
            "mean_active_state", "mean_active_mhz", "peak_mhz", "clock_fraction",
            "power")

    def test_a_missing_library_is_unavailable_with_a_reason(self):
        meter = gpu_state.GpuStateMeter(libraries=("/no/such/libIOReport.dylib",))
        self.assertFalse(meter.available)
        reading = meter.start().stop()
        for key in self.KEYS:
            self.assertIn(key, reading)
        self.assertFalse(reading["available"])
        self.assertTrue(reading["reason"])

    def test_a_probe_that_fails_is_a_reading_not_an_exception(self):
        # The contract is the meter's, not each probe's: whatever a probe
        # raises, the run it measured keeps its row.
        meter = gpu_state.GpuStateMeter(libraries=("/no/such/libIOReport.dylib",))

        def broken():
            raise RuntimeError("the registry moved")
        meter._read = broken
        reading = meter.start().stop()
        for key in self.KEYS:
            self.assertIn(key, reading)
        self.assertFalse(reading["available"])
        self.assertIn("RuntimeError: the registry moved", reading["reason"])

    def test_a_reading_keeps_the_contract(self):
        # On this machine, where IOReport is readable, the keys and the
        # ranges are the contract; which states moved is the OS's choice.
        reading = gpu_state.GpuStateMeter().start().stop()
        for key in self.KEYS:
            self.assertIn(key, reading)
        if reading["available"]:
            self.assertGreaterEqual(reading["active_fraction"], 0.0)
            self.assertLessEqual(reading["active_fraction"], 1.0)
            self.assertAlmostEqual(sum(reading["states"].values()) or 1.0, 1.0)
            if reading["mean_active_mhz"] is not None:
                self.assertLessEqual(reading["mean_active_mhz"],
                                     reading["peak_mhz"])


if __name__ == "__main__":
    unittest.main()
