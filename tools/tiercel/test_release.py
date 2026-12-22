"""Offline gates for the two Qwen gfx1151 profiles. No GPU or weights required."""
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
        for meta in (self.qwen, self.flash):
            self.assertEqual(meta["upstream"], "v0.2.34")
            self.assertEqual(meta["engine_version"], "0.1.84")
            self.assertEqual(meta["revision"], "r2")
            for pin in ("engine_source", "control_source"):
                self.assertRegex(meta[pin], "^[0-9a-f]{40}$")
            self.assertRegex(meta["binary_sha256"], "^[0-9a-f]{64}$")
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

    def test_optional_cache_and_draft_policies(self):
        for meta in (self.qwen, self.flash):
            flash = meta["geometry"] == "flash_next"
            base = ["start.py", "--check", "--runtime", "rt", "--pack", "pack", "--native", "model"]
            base += ["--adapter", "adapter", "--draft", "draft"] if flash else ["--ple", "ple", "--mtp", "mtp"]
            env = meta["launch"]["env"]
            for prefix, value in ((None, None), ("--", "1"), ("--no-", "0")):
                options = {"gdsf": "STRATA_CONV_CACHE_GDSF", "short-prefix": "STRATA_CACHE_SHORT_PREFIX"}
                if flash:
                    options["hybridspec"] = "STRATA_HYBRIDSPEC"
                extra = [prefix + k for k in options] if prefix else []
                with mock.patch.object(sys, "argv", base + extra):
                    cfg = {"env": dict(env)}
                    START.policy_settings(cfg, START.cli(meta))
                    expected = dict(env)
                    if value is not None:
                        expected.update(dict.fromkeys(options.values(), value))
                    self.assertEqual(cfg["env"], expected)
            if not flash:
                self.assertNotIn("STRATA_HYBRIDSPEC", env)
                with mock.patch.object(sys, "argv", base + ["--hybridspec"]):
                    with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                        START.cli(meta)

    def test_policy_binary_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata"
            for name in ("STRATA_CONV_CACHE_GDSF", "STRATA_CACHE_SHORT_PREFIX", "STRATA_HYBRIDSPEC"):
                binary.write_bytes(b"old engine")
                START.check_policy_binary(binary, {name: "0"})
                with self.assertRaisesRegex(SystemExit, name):
                    START.check_policy_binary(binary, {name: "1"})
                binary.write_bytes(name.encode())
                START.check_policy_binary(binary, {name: "1"})

    def test_wave32_policy_and_t2_loader(self):
        for meta, threshold in ((self.flash, "131072"), (self.qwen, "65536")):
            is_flash = meta is self.flash
            args = ["start.py", "--check", "--runtime", "rt", "--pack", "pack", "--native", "model"]
            args += ["--adapter", "a", "--draft", "d"] if is_flash else ["--ple", "p", "--mtp", "mtp"]
            env = meta["launch"]["env"]
            self.assertEqual(env.get("STRATA_TOPK_MULTI_N"), "16" if is_flash else None)
            self.assertEqual(env["STRATA_SELECT_LONG_AT"], threshold)
            self.assertEqual(env["STRATA_SELECT_LONG"], "1")
            self.assertEqual(env["STRATA_ATTN_V3"], "1")
            if is_flash:
                self.assertEqual(env["STRATA_LOOP_VHEAD_ORDER"], "tiled")
                self.assertNotIn("STRATA_HALO_Q4_DOWN_EXACT", env)
            else:
                self.assertEqual(env["STRATA_HALO_Q4_DOWN_EXACT"], "1")
                self.assertNotIn("STRATA_LOOP_VHEAD_ORDER", env)
            wrong = ["--hc-down", "verify"] if is_flash else ["--loop-vhead-order", "asis"]
            with mock.patch.object(sys, "argv", args + wrong), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    START.cli(meta)
            for extra, expected in (([], ("1", "1")), (["--no-attn-v3"], ("1", "0")),
                                    (["--no-select-long"], ("0", "1"))):
                cfg = {"env": env.copy()}
                with mock.patch.object(sys, "argv", args + extra):
                    START.policy_settings(cfg, START.cli(meta))
                self.assertEqual((cfg["env"]["STRATA_SELECT_LONG"], cfg["env"]["STRATA_ATTN_V3"]), expected)
                groups = "16" if is_flash and expected[0] == "1" else None
                self.assertEqual(cfg["env"].get("STRATA_TOPK_MULTI_N"), groups)
                self.assertEqual(cfg["env"]["STRATA_SELECT_LONG_AT"], threshold)
            if is_flash:
                cfg = {"env": env.copy()}
                with mock.patch.object(sys, "argv", args + ["--loop-vhead-order", "asis"]):
                    START.policy_settings(cfg, START.cli(meta))
                self.assertEqual(cfg["env"]["STRATA_LOOP_VHEAD_ORDER"], "asis")

    def test_engine_markers_for_identical_version_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata"
            for name, value, marker, hint in (
                    ("STRATA_SELECT_LONG", "1", b"STRATA_SELECT_LONG_AT", "SELECT_LONG_AT"),
                    ("STRATA_ATTN_V3", "1", b"STRATA_ATTN_V3", "ATTN_V3"),
                    ("STRATA_TOPK_MULTI_N", "16", b"STRATA_TOPK_MULTI_N", "TOPK_MULTI_N"),
                    ("STRATA_LOOP_VHEAD_ORDER", "tiled", b"gdn-vhead-tiled-v1", "corrected Flash-Next")):
                binary.write_bytes(b"old engine")
                with self.assertRaisesRegex(SystemExit, hint):
                    START.check_policy_binary(binary, {name: value})
                binary.write_bytes(marker)
                START.check_policy_binary(binary, {name: value})
            binary.write_bytes(b"old engine")
            START.check_policy_binary(binary, {"STRATA_LOOP_VHEAD_ORDER": "asis"})
            START.check_qwen4_binary(binary, {"STRATA_HALO_Q4_DOWN_EXACT": "0"})
            with self.assertRaisesRegex(SystemExit, "exact HC down"):
                START.check_qwen4_binary(binary, {"STRATA_HALO_Q4_DOWN_EXACT": "2"})

    def test_down_mode_independent_of_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode, value in (("library", "0"), ("exact", "1"), ("verify", "2")):
                _, env = self.cache_config(Path(tmp), "--hc-down", mode, "--hc-inject", "verify")
                self.assertEqual(env["STRATA_HALO_Q4_DOWN_EXACT"], value)
                self.assertEqual(env["STRATA_HALO_Q4_INJECT_EXACT"], "2")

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

    def test_measured_checkpoint_policy_is_local_to_qwen4(self):
        for flag in ("STRATA_CONV_CACHE_GDSF", "STRATA_CACHE_SHORT_PREFIX"):
            self.assertEqual(self.qwen["launch"]["env"][flag], "1")
            self.assertNotIn(flag, self.flash["launch"]["env"])
        self.assertNotIn("STRATA_HYBRIDSPEC", self.qwen["launch"]["env"])
        self.assertNotIn("STRATA_HYBRIDSPEC", self.flash["launch"]["env"])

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

    def cache_config(self, state, *options):
        with mock.patch.object(sys, "argv", ["start.py", "--check", "--runtime", "rt",
                               "--pack", "packs/qwen", "--native", "model", "--ple", "ple", "--mtp", "mtp",
                               *options]):
            args = START.cli(self.qwen)
        self.assertEqual(args.state_dir.name, "v0.2.34-r2")
        cfg = START.resolve(self.qwen["launch"], dict.fromkeys(
            ("pack", "native", "ple", "state", "mtp", "runtime"), "test"))
        START.qwen4_settings(cfg, args, state)
        return cfg["args"], cfg["env"]

    def test_conversations_default_to_ram(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            args, env = self.cache_config(state)
            for name, value in (("--conversation-cache-mib", "8192"), ("--conversation-cache-slots", "4"),
                                ("--conversation-cache-min-free-mib", "16384"), ("--spec-min-p", "0.5"),
                                ("--conversation-spill-mib", "0")):
                self.assertEqual(args.count(name), 1)
                self.assertEqual(START.flag(args, name), value)
            self.assertNotIn("--conversation-spill-dir", args)
            self.assertNotIn("--conversation-spill-persist", args)
            self.assertEqual(env["STRATA_HALO_Q4_ROUTE_PLAN"], "1")
            self.assertNotIn("STRATA_HALO_Q4_ROUTE_PLAN", self.flash["launch"]["env"])
            for name in ("STRATA_HALO_Q4_DEFER_IDLE_SAVE", "STRATA_SESSION_READ", "STRATA_SESSION_SCOPE"):
                self.assertNotIn(name, env)
            self.assertFalse(any(state.iterdir()))
            args, env = self.cache_config(state, "--no-fused-router", "--conversation-cache-mib", "2048")
            self.assertEqual(START.flag(args, "--conversation-cache-mib"), "2048")
            self.assertEqual(env["STRATA_HALO_Q4_ROUTE_PLAN"], "0")

    def test_persistence_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            for options in (("--conversation-cache-mib", "-1"), ("--persist",),
                            ("--conversation-cache-mib", "0", "--persist-conversations")):
                with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        self.cache_config(state, *options)
                    self.assertEqual(exc.exception.code, 2)
            args, env = self.cache_config(state, "--persist-conversations")
            root = state / "conversations"
            self.assertEqual(START.flag(args, "--conversation-spill-dir"), str(root))
            self.assertEqual(root.stat().st_mode & 0o777, 0o700)
            self.assertEqual(args.count("--conversation-spill-persist"), 1)
            self.assertEqual(START.flag(args, "--conversation-spill-mib"), "16384")
            self.assertEqual(START.flag(args, "--session-min-free-mib"), "65536")
            self.assertEqual(env["STRATA_SESSION_READ"], "async")
            self.assertEqual(env["STRATA_HALO_Q4_DEFER_IDLE_SAVE"], "1")
            scope = env["STRATA_SESSION_SCOPE"]
            self.assertTrue(scope)
            self.assertEqual(self.cache_config(state, "--persist-conversations")[1]["STRATA_SESSION_SCOPE"], scope)
            other = self.cache_config(state / "other", "--persist-conversations")
            self.assertNotEqual(other[1]["STRATA_SESSION_SCOPE"], scope)
            # A subsequent default launch leaves the old files alone.
            marker = root / "marker"
            marker.write_text("test data")
            self.assertNotIn("--conversation-spill-persist", self.cache_config(state)[0])
            self.assertEqual(marker.read_text(), "test data")

    def test_unsafe_spill_directory_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "conversations"
            root.mkdir()
            root.chmod(0o755)
            with self.assertRaises(SystemExit):
                self.cache_config(Path(tmp), "--persist-conversations")
            root.rmdir()
            root.symlink_to(tmp, target_is_directory=True)
            with self.assertRaises(SystemExit):
                self.cache_config(Path(tmp), "--persist-conversations")

    def test_same_version_rebuild_requires_enabled_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "engine"
            env = self.cache_config(Path(tmp), "--persist-conversations")[1]
            path.write_bytes(b"STRATA_HALO_Q4_INJECT_EXACT STRATA_HALO_Q4_ROUTE_PLAN strata halo_down_check")
            with self.assertRaisesRegex(SystemExit, "fused routing"):
                START.check_qwen4_binary(path, env)
            path.write_bytes(path.read_bytes() + b" gfx1151 wave32 fused 256x8 router enabled")
            with self.assertRaisesRegex(SystemExit, "deferred saves"):
                START.check_qwen4_binary(path, env)
            path.write_bytes(path.read_bytes() + b" idle saves deferred to shutdown")
            START.check_qwen4_binary(path, env)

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
