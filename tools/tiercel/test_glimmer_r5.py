"""Offline R5 controls, including measurements, launcher selection and release identity."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer
import glimmer_trace
import glimmer_r5_report as report

RAW = report.ROOT / "raw"


def manifest():
    return dict(prefill="gfx1151-r5-mixed", default_precision="mixed", mixed_worker=report.WORKER,
                native_worker=report.WORKER + "-native", mixed_chunk=2048, experimental_a4="all",
                mixed_text_only=True, status="experimental", model_source=report.r4.MODEL, kv_dtype=report.r4.KV,
                long_segment_keys=256, prompt_lookup_default=False, stage_global_kv=True, packed_split=True,
                checkpoints="tools/tiercel/glimmer_weights.json", binary_sha256=report.MIXED,
                native_binary_sha256=report.NATIVE, source="a" * 40, arch="muse_glimmer", backend="hip", gpu="gfx1151")


class R5Tests(unittest.TestCase):
    def edit(self, filename, mutate):
        read = report.read

        def changed(path):
            data = read(path)
            if path == RAW / filename:
                mutate(data)
            return data
        return patch.object(report, "read", changed)

    def test_worker_selection_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mixed, native = root / report.WORKER, root / (report.WORKER + "-native")
            cfg = manifest()
            for build in ("gfx1151-r3-mixed", "gfx1151-r4-mixed", "gfx1151-r5-mixed", "custom-mixed"):
                (root / "BUILD.json").write_text(json.dumps(dict(cfg, prefill=build)))
                self.assertEqual(glimmer.native_worker(root), native)
            with patch.object(report, "sha", side_effect={mixed: report.MIXED, native: report.NATIVE}.__getitem__):
                report.check_package(root, cfg)
                for key, value in (("stage_global_kv", False), ("packed_split", 1), ("source", "bad"),
                                   ("model_source", "f" * 40), ("prompt_lookup_default", True), ("gpu", "gfx1100"),
                                   ("mixed_chunk", 1024), ("long_segment_keys", 1024), ("kv_dtype", "f16"),
                                   ("binary_sha256", report.r4.MIXED), ("native_binary_sha256", report.r4.NATIVE)):
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        report.check_package(root, dict(cfg, **{key: value}))
                for key in cfg:
                    with self.subTest(missing=key), self.assertRaises(ValueError):
                        report.check_package(root, {k: v for k, v in cfg.items() if k != key})
            with patch.object(report, "sha", side_effect={mixed: report.NATIVE, native: report.MIXED}.__getitem__):
                with self.assertRaises(ValueError):
                    report.check_package(root, cfg)

    def test_native_package_requires_one_matching_worker(self):
        cfg = manifest()
        for key in ("mixed_worker", "mixed_chunk", "mixed_text_only", "experimental_a4", "native_binary_sha256"):
            del cfg[key]
        cfg.update(prefill="gfx1151-r5-native", default_precision="native", native_worker=report.WORKER,
                   binary_sha256=report.NATIVE, packed_split=False)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "BUILD.json").write_text(json.dumps(cfg))
            worker = root / report.WORKER
            worker.parent.mkdir()
            worker.touch()
            self.assertEqual(glimmer.native_worker(root), worker)
            with patch.object(report, "sha", return_value=report.NATIVE):
                report.check_package(root, cfg)
                for override in (dict(default_precision="mixed"), dict(native_worker=report.WORKER + "-native"),
                                 dict(mixed_worker=report.WORKER), dict(binary_sha256=report.MIXED),
                                 dict(packed_split=True), dict(stage_global_kv=False)):
                    with self.subTest(override), self.assertRaises(ValueError):
                        report.check_package(root, dict(cfg, **override))
                (root / (report.WORKER + "-a4-lab")).touch()
                with self.assertRaisesRegex(ValueError, "only the native worker"):
                    report.check_package(root, cfg)

    def test_all_measurements(self):
        text = "\n".join(report.verify_r5())
        self.assertIn("20,604,588", text)
        self.assertIn("190,971,904", text)
        self.assertIn("96,682", text)
        self.assertIn("Exploratory", text)

    def test_reject_mismatched_cold_and_warm_requests(self):
        for key in ("fresh", "reused", "cache_bytes", "sha256", "prompt_sha256", "prefill_tps", "prompt_ms"):
            def change(d):
                d["runs"][1][key] = 1
            with self.subTest(key=key), self.edit("mixed-8192-c.json", change), self.assertRaises(ValueError):
                report.source_measurement(RAW, "mixed", 8192)
        for key, value in (("binary_sha256", report.r4.MIXED), ("draft", False), ("prompt_lookup", True),
                           ("profile", "native"), ("date_in_template", "2030-01-01")):
            with self.subTest(key=key), self.edit("mixed-96682-b.json", lambda d: d.update({key: value})), \
                    self.assertRaises(ValueError):
                report.source_measurement(RAW, "mixed", 96682)
        with self.edit("native-8192-d.json", lambda d: d["runs"][-1].update(reused=0, fresh=8192)), \
                self.assertRaises(ValueError):
            report.source_measurement(RAW, "native", 8192)

    def test_raw_scores_and_retrieval(self):
        with self.edit("logits-r5.json", lambda d: d[0].update(candidate_sha256="b" * 64)), \
                self.assertRaises(ValueError):
            report.numerical_checks(RAW)
        with self.edit("six-r5.json", lambda d: d["retrieval"].update(correct=5)), self.assertRaises(ValueError):
            report.retrieval(RAW)
        with self.edit("six-r4.json", lambda d: d["runs"][1].update(prompt=8192)), self.assertRaises(ValueError):
            report.retrieval(RAW)

        # The same wrong string on both workers is still a failure, even if
        # the summary claims all codes are correct and every replay agrees.
        read = report.read

        def both_wrong(path):
            data = read(path)
            if path.name.startswith("six-"):
                for r in data["runs"]:
                    if r["label"] in ("cold", "return"):
                        r["sha256"] = "0" * 64
            return data
        with patch.object(report, "read", both_wrong), self.assertRaises(ValueError):
            report.retrieval(RAW)

    def test_missing_and_duplicate_timing(self):
        control = [(1, "a", 0, 0.1), (1, "b", 0, 0.2)]
        self.assertEqual(report.paired_medians(control, "a", "b", 1), {1: [.1, .2]})
        for item in (control[:1], control * 2, [control[0], (1, "b", 0, float("nan"))],
                     [control[0], (1, "b", 0, 0)], [control[0], (1, "b", 1, .2)]):
            with self.subTest(rows=item), self.assertRaises(ValueError):
                report.paired_medians(item, "a", "b", 1)
        with self.edit("gpu.json", lambda d: d["tests"].update({"muse.split_encode": "skipped"})), \
                self.assertRaises(ValueError):
            report.kernel_checks(RAW)

    def test_trace_uses_only_the_prompt(self):
        def event(name, n, start, queue=1):
            kernel = f"gufo::models::muse_glimmer::rocm::(anonymous namespace)::{name}()"
            return dict(Kernel_Name=kernel, Queue_Id=queue, Grid_Size_X=n * 256,
                        Start_Timestamp=start, End_Timestamp=start + 2)

        events = []
        for i, size in enumerate((512, 2048, 2048, 2048, 1792, 256)):
            events.extend([event("EmbedKernel", size, 10 * i), event("CapKernel", 1, 10 * i + 4)])
        got = glimmer_trace.summarize(events[::-1], 8192)
        self.assertEqual(got["batches"], [2048, 2048, 2048, 1792, 256])
        self.assertEqual(got["kernels"]["CapKernel"], {"calls": 5, "ns": 10})
        for bad in (events[2:], events[:-1], events + [event("Mix", 1, 20)],
                    events + [event("Mix", 1, 23, 2)]):
            with self.assertRaises(ValueError):
                glimmer_trace.summarize(bad, 8192)
        native = [event(name, size, 10 * i + offset) for i in range(4) for name, size, offset in
                  (("EmbedKernel", 2048, 0), ("GemmKernel<128, true>", 1, 4), ("CapKernel", 1, 8))]
        got = glimmer_trace.summarize(native[::-1], 8192, native=True)
        self.assertEqual((got["batches"], got["span_ns"], got["gap_ns"]), ([2048] * 4, 40, 16))
        with self.assertRaises(ValueError):
            glimmer_trace.summarize(native, 8192)
        for bad in (events, native[:-1], native + [event("GemmKernel4<128>", 1, 2)]):
            with self.assertRaises(ValueError):
                glimmer_trace.summarize(bad, 8192, native=True)
        with self.edit("trace-r5-65536.json", lambda d: d["kernels"].pop("StageKvKernel")), \
                self.assertRaises(ValueError):
            report.trace_share(RAW, "r5", 65536)

    def test_audit_and_cache(self):
        with self.edit("isa-mixed.json", lambda d: d["kernels"][0].update(vgpr_spill_count=1)), \
                self.assertRaises(ValueError):
            report.validate_worker(RAW, "mixed")
        with self.edit("http-native.json", lambda d: next(
                r for r in d["requests"] if r["label"] == "blue").update(cached_tokens=425)), \
                self.assertRaises(ValueError):
            report.validate_worker(RAW, "native")
        with self.edit("pressure.json", lambda d: d["runs"][5].update(evictions=1)), self.assertRaises(ValueError):
            report.branching(RAW)


if __name__ == "__main__":
    unittest.main()
