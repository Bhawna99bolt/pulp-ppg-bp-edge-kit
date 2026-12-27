# Copyright (c) 2026 Bhawna Ahirwar | MIT License
"""Standard-library self tests for pulp-ppg-bp-edge-kit."""
import os
import tempfile
import unittest

from ppg_bp_edge_kit import (
    FS, WINDOW_SAMPLES, IntegerSQAGate, MixedPrecisionBPNet,
    calibration_demo, generate_c_header
)


def clean_ppg():
    # Four smooth pulses across five seconds; deterministic 12-bit waveform.
    out = []
    for i in range(WINDOW_SAMPLES):
        phase = (i % 125) / 125.0
        # Fast systolic rise, gradual decay, with a small dicrotic rebound.
        if phase < 0.18:
            y = 900.0 + 1700.0 * phase / 0.18
        elif phase < 0.62:
            y = 2600.0 - 1050.0 * (phase - 0.18) / 0.44
        elif phase < 0.72:
            y = 1550.0 + 180.0 * (phase - 0.62) / 0.10
        else:
            y = 1730.0 - 830.0 * (phase - 0.72) / 0.28
        out.append(int(y))
    return out


class PPGEdgeKitTests(unittest.TestCase):
    def test_motion_artifact_energy_gate(self):
        gate = IntegerSQAGate()
        clean = gate.evaluate(clean_ppg())
        self.assertTrue(clean["accept"], clean)
        noisy = clean_ppg()
        # Inject high-amplitude alternating bursts, a motion-like broadband component.
        for i in range(80, 160):
            noisy[i] = 4095 if i % 2 else 0
        rejected = gate.evaluate(noisy)
        self.assertFalse(rejected["accept"], rejected)
        self.assertIn("motion_burst", rejected["reasons"])

    def test_int2_int4_int8_inference_consistency(self):
        ppg = clean_ppg()
        outputs = []
        for bits in (2, 4, 8):
            pred = MixedPrecisionBPNet(bits, bits).infer(ppg)
            self.assertGreater(pred["sbp"], pred["dbp"])
            self.assertTrue(70.0 < pred["dbp"] < 100.0)
            self.assertTrue(90.0 < pred["sbp"] < 150.0)
            outputs.append(pred)
        # The compact architecture should remain numerically stable across bit widths.
        for pred in outputs[1:]:
            self.assertLess(abs(pred["sbp"] - outputs[0]["sbp"]), 8.0)
            self.assertLess(abs(pred["dbp"] - outputs[0]["dbp"]), 8.0)

    def test_15_sample_rls_error_reduction(self):
        result = calibration_demo()
        self.assertEqual(result["samples"], 15)
        self.assertGreater(result["reduction"], 0.50, result)

    def test_c99_header_export(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ppg_bp_pulp.h")
            self.assertEqual(generate_c_header(path), path)
            with open(path, "r", encoding="utf-8") as f:
                header = f.read()
            self.assertIn("#include <stdint.h>", header)
            self.assertIn("ppg_bp_rls_predict", header)
            self.assertIn("ppg_bp_sqa_accept", header)
            self.assertIn("PPG_BP_WINDOW_SAMPLES 625", header)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PPGEdgeKitTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("PASS: pulp-ppg-bp-edge-kit PoC verified")
