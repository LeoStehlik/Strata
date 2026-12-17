"""Offline gates for the two published gfx1151 profiles. No GPU or weights required."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent / "release"
SPEC = importlib.util.spec_from_file_location("start", HERE / "start.py")
START = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(START)


class Profiles(unittest.TestCase):
    def setUp(self):
        self.qwen, self.flash = [json.loads((HERE / f"{name}.json").read_text())
                                 for name in ("qwen4-q8-bf16", "flash-next-t2")]

    def test_install_guide_tracks_both_profiles(self):
        guide = (HERE.parents[2] / "docs" / "SKEPTIKAL_TECHIE.md").read_text()
        # Verify the executable against the selected archive, never against a
        # hand-copied digest that still belongs to the previous release.
        self.assertIn('json.load(open("BUILD.json"))["binary_sha256"]', guide)
        for meta in (self.qwen, self.flash):
            self.assertIn(meta["engine_source"], guide)
            self.assertIn(meta["control_source"], guide)
            self.assertIn(meta["upstream"], guide)
            self.assertIn(meta["engine_version"], guide)

    def test_isolation_and_inputs(self):
        self.assertEqual(self.qwen["engine_source"], self.flash["engine_source"])
        self.assertEqual(self.qwen["control_source"], self.flash["control_source"])
        self.assertNotEqual(self.qwen["geometry"], self.flash["geometry"])
        self.assertNotEqual(self.qwen["binary_sha256"], self.flash["binary_sha256"])
        for meta in (self.qwen, self.flash):
            cfg = meta["launch"]
            self.assertNotIn("api_key", cfg)
            self.assertNotIn("host", cfg)
            self.assertNotIn("/home/", json.dumps(cfg))
            self.assertEqual(cfg["parallel"], 1)
            self.assertEqual(START.flag(cfg["args"], "--kv"), "int8")
            self.assertEqual(cfg["env"]["STRATA_CACHE_MESSAGE_BOUNDARY"], "1")

    def test_agent_defaults_and_independent_overrides(self):
        for meta in (self.qwen, self.flash):
            for args_off, recovery_off in ((False, False), (False, True), (True, False), (True, True)):
                cfg = START.resolve(meta["launch"], dict.fromkeys(
                    ("pack", "native", "ple", "state", "mtp", "runtime", "control", "draft", "adapter"), "test"))
                switches = mock.Mock(no_tool_args_as_written=args_off, no_thinking_recovery=recovery_off)
                START.agent_settings(cfg, switches)
                self.assertEqual(cfg["env"]["STRATA_TOOL_ARGS_AS_WRITTEN"], "0" if args_off else "1")
                self.assertIs(cfg["think_eos_ban"], not recovery_off)
                self.assertIs(cfg["reasoning_close_retry"], not recovery_off)

    def test_qwen4(self):
        cfg = self.qwen["launch"]
        self.assertEqual(self.qwen["geometry"], "q4_lite")
        self.assertEqual(cfg["drafting"], "mtp")
        self.assertNotIn("--loop-adapter", cfg["args"])
        self.assertNotIn("STRATA_Q8_INPLACE", cfg["env"])
        self.assertNotIn("STRATA_Q8_PACKED", cfg["env"])
        self.assertEqual(cfg["env"]["STRATA_HALO_Q4_EXACT"], "0")
        self.assertEqual(cfg["env"]["STRATA_PF_FUSED"], "0")
        self.assertEqual(START.flag(cfg["args"], "--spec"), "3")
        self.assertEqual(START.flag(cfg["args"], "--prefill"), "4096")
        self.assertEqual(START.flag(cfg["args"], "--ple-gguf"), "{ple}")
        self.assertEqual(hashlib.sha256(START.ranks()).hexdigest(),
                         "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c")

    def test_injection_is_scoped_to_the_new_qwen4_profile(self):
        env = self.qwen["launch"]["env"]
        self.assertEqual(env["STRATA_HALO_Q4_INJECT_EXACT"], "1")
        self.assertNotIn("STRATA_HALO_Q4_INJECT_EXACT", self.flash["launch"]["env"])
        for meta in (self.qwen, self.flash):
            self.assertNotIn("STRATA_PF_FUSE_INJECT", meta["launch"]["env"])

    def test_injection_cli(self):
        base = ["start.py", "--check", "--runtime", "rt", "--pack", "pack", "--native", "model"]
        qwen = base + ["--ple", "ple", "--mtp", "mtp"]
        flash = base + ["--adapter", "adapter", "--draft", "draft"]
        with mock.patch.object(sys, "argv", qwen):
            self.assertIsNone(START.cli(self.qwen).hc_inject)  # use the packaged profile
        for mode in ("exact", "library", "verify"):
            with self.subTest(mode=mode), mock.patch.object(sys, "argv", qwen + ["--hc-inject", mode]):
                self.assertEqual(START.cli(self.qwen).hc_inject, mode)
        for meta, args, mode in ((self.flash, flash, "exact"), (self.qwen, qwen, "approximate")):
            with mock.patch.object(sys, "argv", args + ["--hc-inject", mode]):
                with self.assertRaises(SystemExit) as exc, contextlib.redirect_stderr(io.StringIO()):
                    START.cli(meta)
                self.assertEqual(exc.exception.code, 2)

    def test_flash_keeps_the_service_recurrence(self):
        # The host clears this inherited switch. Do not select a different
        # summation order for the downloadable profile.
        self.assertNotIn("STRATA_GDN_CHUNKED", self.flash["launch"]["env"])

    def test_flash_next(self):
        cfg = self.flash["launch"]
        self.assertEqual(self.flash["geometry"], "flash_next")
        self.assertEqual(cfg["drafting"], "dflash2")
        self.assertEqual(cfg["env"]["STRATA_PF_FUSED"], "1")
        self.assertNotIn("STRATA_HALO_Q4", cfg["env"])
        self.assertEqual(START.flag(cfg["args"], "--loop-passes"), "2")
        self.assertEqual(START.flag(cfg["args"], "--prefill"), "16384")
        self.assertEqual(START.flag(cfg["user_args"], "--spec"), "8")
        self.assertEqual(START.flag(cfg["args"], "--conversation-spill-dir"), "{state}/spill")

    def test_private_writes_and_bad_hash(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "probe"
            START.write_private(target, b"example")
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(SystemExit):
                START.require(target, "00" * 32)


if __name__ == "__main__":
    unittest.main()
