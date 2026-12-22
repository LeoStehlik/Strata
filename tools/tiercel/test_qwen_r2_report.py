"""Offline regression checks for the Qwen R2 evidence validator."""
import hashlib
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_r2_report as report


class QwenEvidence(unittest.TestCase):
    def setUp(self):
        stream = redirect_stdout(io.StringIO())
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)
        self.data = report.read(report.DATA / "gpu.json")

    def test_builds(self):
        report.check_builds(self.data["builds"])
        self.data["builds"]["flash-next-t2"]["binary"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "pins"):
            report.check_builds(self.data["builds"])

    def test_adapter(self):
        records = self.data["adapter"]
        report.check_adapter(records)
        for k in ("tiled", "default"):
            records[k]["fingerprint"] = records["asis"]["fingerprint"]
        with self.assertRaisesRegex(ValueError, "isolation"):
            report.check_adapter(records)

    def test_whole_sweep(self):
        report.check_decode(self.data["decode"])
        self.assertEqual(report.check_projection(self.data["projection"]), 191547200)

    def test_one_bit_fails(self):
        shapes = self.data["projection"]
        shapes["4089"]["bit_mismatches"]["down"][63] = 1
        with self.assertRaisesRegex(ValueError, "bit parity"):
            report.check_projection(shapes)

    def test_recorded_arm_must_be_complete(self):
        rows = self.data["decode"]["flash"]["selection_us"]
        rows["8/131072"][1].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report.check_decode(self.data["decode"])

    def test_elapsed_time_uses_control_denominator(self):
        self.assertAlmostEqual(report.compare([[9, 10, 15], [6, 8, 9]], 3)[2], 20.0)
        for bad in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                report.compare([[1], [bad]], 1)

    def test_adapter_replay_needs_state_separation(self):
        actual = report.read(report.DATA / "replay.json")
        report.check_replays(actual)
        actual["adapter"]["tiled"]["fingerprint_rejection"] = False
        with self.assertRaisesRegex(ValueError, "legacy session accepted"):
            report.check_replays(actual)

    def test_replays_require_the_same_ids(self):
        actual = report.read(report.DATA / "replay.json")
        actual["flash"]["attention"]["requests"][-1]["token_ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "token sequence"):
            report.check_replays(actual)

    def test_projection_fallback(self):
        actual = report.read(report.DATA / "replay.json")
        actual["fault"]["disabled"] = 0
        with self.assertRaisesRegex(ValueError, "fallback"):
            report.check_replays(actual)

    def test_source_controls(self):
        cold = report.read(report.DATA / "cold.json")
        worker = self.data["builds"]["qwen4-q8-bf16"]["binary"]
        report.check_cold(cold, worker)
        cold["A2"]["requests"][1]["reused"] = 10
        with self.assertRaisesRegex(ValueError, "was warm"):
            report.check_cold(cold, worker)

    def test_all_policies_agree_on_wrong_answer(self):
        cold = report.read(report.DATA / "cold.json")
        for arm in cold.values():
            row = arm["requests"][0]
            row["token_ids"][2] += 1
            row["output_sha"] = hashlib.sha256(str(row["token_ids"]).encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "unexpected answer"):
            report.check_cold(cold, self.data["builds"]["qwen4-q8-bf16"]["binary"])

    def test_hidden_fallback_cannot_count_as_a_fast_run(self):
        cold = report.read(report.DATA / "cold.json")
        cold["B1"]["down"]["disabled"] = 1
        with self.assertRaisesRegex(ValueError, "automatic fallback"):
            report.check_cold(cold, self.data["builds"]["qwen4-q8-bf16"]["binary"])

    def test_packaged_launch_is_independent_of_lab_environment(self):
        cold = report.read(report.DATA / "cold.json")
        package = report.read(report.DATA / "launcher.json")
        worker = self.data["builds"]["qwen4-q8-bf16"]["binary"]
        report.check_launchers(cold, package, worker)
        package["B1"]["flags"]["EVICT_VRAM_PAGE_CACHE"] = "1"
        with self.assertRaisesRegex(ValueError, "launcher settings"):
            report.check_launchers(cold, package, worker)

    def test_reference_layer_uses_matched_weights(self):
        rows = self.data["reference_layer"]
        report.reference_layer(rows)
        rows[0]["gguf_fixed_matched"] = rows[0]["gguf_fixed_HF"]
        with self.assertRaisesRegex(ValueError, "reference"):
            report.reference_layer(rows)

    def test_windows_follow_actual_launches(self):
        counts = report.read(report.DATA / "checks.json")
        raw = report.read(report.DATA / "windows.json")
        report.check_windows(raw, counts)
        raw["q4"]["selection"]["freq"]["1"] += 1
        with self.assertRaisesRegex(ValueError, "observed widths"):
            report.check_windows(raw, counts)

    def test_injection_does_not_disable_down(self):
        records = report.read(report.DATA / "replay.json")
        records["inject_fault"]["unaffected"] = {}
        with self.assertRaisesRegex(ValueError, "unrelated projection"):
            report.check_replays(records)

    def test_real_dispatch(self):
        records = report.read(report.DATA / "replay.json")
        checks = report.read(report.DATA / "checks.json")
        report.check_trace(checks, self.data, records)
        checks["flash"]["kernels"]["attn_chunk_q8_v3_kernel"] = 0
        with self.assertRaisesRegex(ValueError, "missing"):
            report.check_trace(checks, self.data, records)

    def test_generator_rejects_mismatched_prompts(self):
        from qwen_r2_inputs import command
        row = report.read(report.DATA / "cold.json")["A1"]["requests"][0]
        with self.assertRaisesRegex(ValueError, "input mismatch"):
            command(row, row["name"], [0] * row["prompt_n"])

    def test_decode_switch_must_be_effective(self):
        actual = report.read(report.DATA / "replay.json")
        actual["q4"]["selection"]["flags"]["SELECT_LONG"] = "0"
        with self.assertRaisesRegex(ValueError, "policy mismatch"):
            report.check_replays(actual)

    def test_invalid_activation_count(self):
        actual = report.read(report.DATA / "replay.json")
        actual["normal"]["projection_checks"]["4089"]["elements"] -= 1
        with self.assertRaisesRegex(ValueError, "verification"):
            report.check_replays(actual)


if __name__ == "__main__":
    unittest.main()
