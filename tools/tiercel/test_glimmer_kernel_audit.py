"""Small offline fixtures for the ROCm metadata checks."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import glimmer_kernel_audit as audit

META = """amdhsa.target: amdgcn-amd-amdhsa--gfx1151
amdhsa.kernels:
  - .args:
    .name: probe
    .symbol: probe.kd
    .sgpr_count: 21
    .vgpr_count: 42
    .sgpr_spill_count: 0
    .vgpr_spill_count: 0
    .group_segment_fixed_size: 1234
    .private_segment_fixed_size: 0
    .uses_dynamic_stack: false
"""
ISA = """0000000000000a00 <probe>:
    v_add_f32_e32 v1, v1, v2
    s_endpgm
"""


class TestGlimmerAudit(unittest.TestCase):
    def entry(self, metadata=META, assembly=ISA):
        rows = list(audit.entries(metadata, assembly))
        self.assertEqual(len(rows), 1)
        return rows[0]

    def test_public_register_counts(self):
        row = self.entry()
        self.assertEqual(row["vgpr_count"], 42)
        self.assertEqual(row["group_segment_fixed_size"], 1234)
        self.assertFalse(audit.flagged(row))

    def test_each_indicator_is_independent(self):
        for name in ("sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size"):
            with self.subTest(field=name):
                self.assertTrue(audit.flagged(self.entry(META.replace(name+": 0", name+": 1"))))
        self.assertTrue(audit.flagged(self.entry(META.replace("false", "true"))))
        self.assertTrue(audit.flagged(self.entry(assembly=ISA.replace("v_add_f32_e32", "scratch_load_b32"))))

    def test_boundaries(self):
        other = ISA.replace("probe", "other").replace("s_endpgm", "scratch_store_b32 v1")
        self.assertFalse(audit.flagged(self.entry(assembly=ISA+other)))
        with self.assertRaises(ValueError):
            self.entry(assembly=other)

    def test_reject_incomplete_or_duplicate_evidence(self):
        for text in (META.replace("gfx1151", "gfx1100"), META+META, META.replace("probe.kd", "other.kd"),
                     META.replace("false", "maybe"), META.replace(".sgpr_count:", ".bogus:")):
            with self.subTest(text=text), self.assertRaises((KeyError, ValueError)):
                self.entry(text)


if __name__ == "__main__":
    unittest.main()
