"""Offline R4 checks, including invalid manifests and tampered measurements."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer
import glimmer_r4_report as r4


class CandidateTests(unittest.TestCase):
    def manifest(self):
        return dict(prefill="gfx1151-r4-mixed", default_precision="mixed", mixed_worker=r4.WORKER,
                    native_worker=r4.WORKER + "-native", mixed_chunk=2048, experimental_a4="all",
                    mixed_text_only=True, status="experimental", model_source=r4.MODEL, kv_dtype=r4.KV,
                    long_segment_keys=256, prompt_lookup_default=False,
                    checkpoints="tools/tiercel/glimmer_weights.json", binary_sha256=r4.MIXED,
                    native_binary_sha256=r4.NATIVE, source="a" * 40)

    def test_worker_loader_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = self.manifest()
            (root / "BUILD.json").write_text(json.dumps(manifest))
            mixed, native = root / r4.WORKER, root / (r4.WORKER + "-native")
            self.assertEqual(glimmer.worker_paths(root), (native, native, mixed))
            with patch.object(r4, "sha", side_effect={mixed: r4.MIXED, native: r4.NATIVE}.__getitem__):
                r4.check_package(root, manifest)
                for key, value in (("model_source", "b" * 40), ("source", "bad"), ("binary_sha256", r4.OLD_MIXED),
                                   ("native_binary_sha256", r4.OLD_NATIVE), ("kv_dtype", "f16"),
                                   ("long_segment_keys", 1024), ("prompt_lookup_default", True)):
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        r4.check_package(root, dict(manifest, **{key: value}))

    def test_full_r4_evidence(self):
        text = "\n".join(r4.verify_r4())
        for marker in ("65,536", "262,144", "53 kernels", "48 kernels", "24 matching sequences"):
            self.assertIn(marker, text)

    def test_missing_or_changed_measurement(self):
        original = r4.read
        for key in ("sha256", "reused", "cache_bytes", "prompt_sha256", "prefill_tps", "prompt_ms"):
            def edited(path):
                data = original(path)
                if path.name == "src-65536-b-r4.json":
                    data["runs"][1][key] = -1
                return data
            with self.subTest(key=key), patch.object(r4, "read", side_effect=edited), self.assertRaises(ValueError):
                r4.source_measurement(r4.ROOT / "raw", 65536)

    def test_repeated_but_wrong_cache_sizes(self):
        original = r4.read

        def edited(path):
            data = original(path)
            if path.stem.endswith("-r4"):
                for r in data["runs"][1:]:
                    r["cache_bytes"] += 8
            return data
        with patch.object(r4, "read", side_effect=edited), self.assertRaisesRegex(ValueError, "snapshot reduction"):
            r4.source_measurement(r4.ROOT / "raw", 8192)

    def test_claimed_lookup_must_actually_run(self):
        original = r4.read

        def edited(path):
            data = original(path)
            if path.name == "edit-on2.json":
                data["runs"][0]["lookup_accepted"] = 0
            return data
        with patch.object(r4, "read", side_effect=edited), self.assertRaises(ValueError):
            r4.lookup_checks(r4.ROOT / "raw")

    def test_incomplete_or_inconsistent_controls(self):
        original = r4.read
        for file, path, value, verify in (
            ("numerics", ("control", "r4", "verification", 5, "changed"), 1, r4.numerical_checks),
            ("numerics", ("prefill_input", "sha256"), "bad", r4.numerical_checks),
            ("pressure-r4", ("runs", 4, "sha256"), "bad", r4.rotation),
            ("pressure-r4", ("runs", 8, "entries"), 2, r4.rotation),
            ("pressure-r3", ("runs", 8, "evictions"), 0, r4.rotation),
            ("pressure-r4-520", ("runs", 8, "reused"), 8192, r4.rotation),
            ("pressure-r3-735", ("runs", 8, "entries"), 2, r4.rotation),
            ("configurations", ("candidate", "flags", "STRATA_MUSE_LONG_SEGMENTS"), True, r4.segment_control),
            ("check-branch-solo", ("runs", 2, "reused"), 0, r4.branch_checks),
            ("wave", ("pairs", 1, "ref_ms"), [], r4.kernel_timings),
            ("edit-on1", ("runs", 0, "lookup_accepted"), 359, r4.lookup_checks),
            ("oc2-on", ("original_ok",), False, lambda p: r4.opencode_checks(p.parent)),
            ("http-native", ("requests", -1, "cached_tokens"), 0,
             lambda p: r4.restore_checks(p, "native", r4.NATIVE)),
        ):
            def edited(f):
                data = original(f)
                if f.name == file + ".json":
                    node = data
                    for k in path[:-1]:
                        node = node[k]
                    node[path[-1]] = value
                return data
            with self.subTest(file=file, path=path), patch.object(r4, "read", side_effect=edited):
                with self.assertRaises(ValueError):
                    verify(r4.ROOT / "raw")


if __name__ == "__main__":
    unittest.main()
