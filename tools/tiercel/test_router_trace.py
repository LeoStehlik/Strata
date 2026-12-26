"""Small offline checks for the HIP release and profiling helpers."""
import importlib.util
from pathlib import Path
import unittest


def helper(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cuid = helper("hip_cuid")
trace = helper("router_trace")


def row(name, start, stream=1, y=1):
    return {"Agent_Id": "Agent 1", "Queue_Id": "2", "Stream_Id": str(stream), "Kernel_Name": name,
            "Start_Timestamp": str(start), "End_Timestamp": str(start + 9), "Workgroup_Size_Y": str(y)}


class TestHIP(unittest.TestCase):
    def test_move_directory(self):
        def unit(root, source="foo.cu", mode="ON"):
            path = str(Path(root).resolve())
            return cuid.unit_id(path, ["-DUSE=" + mode, "-I" + path + "/src", "-c", path + "/src/" + source])

        a = unit("one")
        self.assertRegex(a, r"^[0-9a-f]{16}$")
        self.assertEqual(a, unit("some-other-folder"))
        self.assertNotEqual(a, unit("one", "bar.cu"))
        self.assertNotEqual(a, unit("one", mode="OFF"))

    def test_pairs_by_stream(self):
        prefix = "void strata::kernels::(anonymous namespace)::"
        proj = row("bf16_f32_mmvf_rows_kernel<256, 4, 4, true, true>(...)", 0)
        base = row(prefix + "route_and_plan_256x8_m4_kernel<false>(...)", 20, y=3)
        fused = row(prefix + "router_gemv_and_plan_256x8_kernel<3, 4, true, false>(...)", 60)
        left = trace.samples([proj, row("other", 3, stream=2), base], False)
        right = trace.samples([fused], True)
        self.assertEqual(trace.report(left, right)["3"]["baseline_ns"], 18)
        self.assertEqual(right, {3: [9]})
        for rows, flag in (([proj, row("other", 10), base], False), ([base], False), ([proj], False),
                           ([proj, dict(base, Start_Timestamp="7")], False), ([fused], False), ([base], True)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                trace.samples(rows, flag)
        with self.assertRaises(ValueError):
            trace.report(left, {3: [1, 2]})


if __name__ == "__main__":
    unittest.main()
