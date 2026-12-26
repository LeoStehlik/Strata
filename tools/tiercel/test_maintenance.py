"""Offline checks for Skeptikal Strata maintenance packages."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("maintenance_check", HERE / "maintenance_check.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fifo = self.root / "terminal/serve/fifo_lock.py"
        fifo.parent.mkdir(parents=True)
        fifo.touch()
        self.control = "c" * 40
        self.build = self.root / "BUILD.json"

    def test_server_progress_stays_out_of_json(self):
        def replay(queue):
            print("request finished")
            return {"queue": queue}

        with patch("sys.argv", ["maintenance_check.py", "--queue"]), \
                patch.object(check, "service_checks", side_effect=replay), \
                patch.object(check, "xml_cases", return_value={}), \
                patch.object(check, "glimmer_cases", return_value={}), \
                patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch("sys.stderr", new_callable=io.StringIO) as err:
            check.main()
        self.assertTrue(json.loads(out.getvalue())["server"]["queue"])
        self.assertIn("request finished", err.getvalue())

    def test_only_the_control_pin_and_revision_change_for_qwen(self):
        path = "tools/tiercel/release/qwen4-q8-bf16.json"
        reference = (HERE / "release" / Path(path).name).read_bytes()
        (self.root / path).parent.mkdir(parents=True)
        (self.root / path).write_bytes(reference)
        b = dict(json.loads(reference), revision="r2.1", control_source=self.control)
        self.build.write_text(json.dumps(b))
        with patch.object(check, "digest", return_value=check.QWEN):
            self.assertEqual(check.package(self.root, self.control)["workers"], 1)
            with self.assertRaisesRegex(ValueError, "Control"):
                check.package(self.root, "b" * 40)
            b["launch"]["env"]["STRATA_CONV_CACHE_GDSF"] = "0"
            self.build.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "profile"):
                check.package(self.root)
        with patch.object(check, "digest", return_value="0" * 64):
            self.build.write_text(json.dumps(dict(json.loads(reference), revision="r2.1", control_source=self.control)))
            with self.assertRaisesRegex(ValueError, "worker"):
                check.package(self.root)

    def test_r22_preserves_launch_profiles_and_refuses_a_substituted_worker(self):
        data = self.root / "tools/tiercel/release"
        data.mkdir(parents=True)
        for name, sha in (("qwen4-q8-bf16", check.QWEN), ("flash-next-t2", check.FLASH)):
            ref = HERE / "release" / (name + ".json")
            (data / ref.name).write_bytes(ref.read_bytes())
            b = check.qwen_manifest(self.root, name, self.control)
            self.assertEqual(b["launch"], json.loads(ref.read_bytes())["launch"])
            self.assertEqual(b["binary_sha256"], sha)
            self.assertEqual(b["revision"], "r2.2")
            self.build.write_text(json.dumps(b))
            with patch.object(check, "digest", return_value=sha):
                self.assertEqual(check.package(self.root, self.control)["workers"], 1)
                b["launch"]["parallel"] += 1
                self.build.write_text(json.dumps(b))
                with self.assertRaisesRegex(ValueError, "profile"):
                    check.package(self.root)
            self.build.write_text(json.dumps(check.qwen_manifest(self.root, name, self.control)))
            with patch.object(check, "digest", return_value=check.NATIVE), self.assertRaisesRegex(ValueError, "worker"):
                check.package(self.root)

    def test_native_uses_the_measured_worker_at_the_standard_path(self):
        (self.root / "bin").mkdir()
        (self.root / "bin/strata-muse-glimmer").touch()
        b = dict(revision="r5.2", source=self.control, control_source=self.control, engine_source=check.G52_SOURCE,
                 binary_sha256=check.NATIVE, native_worker="bin/strata-muse-glimmer", gpu="gfx1151",
                 arch="muse_glimmer", default_precision="native", prompt_lookup_default=False,
                 prefill="gfx1151-r5-native", stage_global_kv=True, packed_split=False)
        self.build.write_text(json.dumps(dict(b, revision="r5.3")))
        with patch.object(check, "digest", return_value=check.NATIVE):
            self.assertEqual(check.package(self.root, self.control)["workers"], 1)
        self.build.write_text(json.dumps(b))
        with patch.object(check, "digest", return_value=check.NATIVE) as digest:
            self.assertEqual(check.package(self.root, self.control)["workers"], 1)
            digest.assert_called_once_with(self.root / "bin/strata-muse-glimmer")
            for override in (dict(default_precision="mixed"), dict(prefill="gfx1151-r5-mixed"),
                             dict(binary_sha256=check.GLIMMER), dict(revision="r5.1"), dict(packed_split=True),
                             dict(engine_source=check.G_SOURCE)):
                self.build.write_text(json.dumps(dict(b, **override)))
                with self.subTest(override), self.assertRaises(ValueError):
                    check.package(self.root)

        self.build.write_text(json.dumps(b))
        (self.root / "bin/strata-muse-glimmer-native").touch()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            check.package(self.root)

    def test_native_maintenance_runs_only_glimmer_server_checks(self):
        with patch("sys.argv", ["maintenance_check.py", "--package"]), \
                patch.object(check, "package", return_value={"revision": "r5.2"}), \
                patch.object(check, "service_checks", return_value={}), \
                patch.object(check, "xml_cases", side_effect=AssertionError("Qwen check on Glimmer")), \
                patch.object(check, "glimmer_cases", return_value={"passed": True}), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            check.main()
        self.assertTrue(json.loads(out.getvalue())["glimmer"]["passed"])

    def test_glimmer_requires_both_workers_and_the_same_control(self):
        b = dict(revision="r5.1", source=self.control, control_source=self.control, engine_source=check.G_SOURCE,
                 binary_sha256=check.GLIMMER, native_binary_sha256=check.NATIVE, gpu="gfx1151",
                 arch="muse_glimmer", default_precision="mixed", prompt_lookup_default=False,
                 prefill="gfx1151-r5-mixed")
        self.build.write_text(json.dumps(b))
        with patch.object(check, "digest", side_effect=[check.GLIMMER, check.NATIVE]):
            self.assertEqual(check.package(self.root, self.control)["workers"], 2)
        with patch.object(check, "digest", return_value=check.GLIMMER):
            with self.assertRaisesRegex(ValueError, "native"):
                check.package(self.root)
        for override in (dict(source="b" * 40), dict(prompt_lookup_default=True),
                         dict(default_precision="native"), dict(revision="r6")):
            with self.subTest(override):
                self.build.write_text(json.dumps(dict(b, **override)))
                with self.assertRaises(ValueError):
                    check.package(self.root)


if __name__ == "__main__":
    unittest.main()
