"""Check real HIP selection separately from tests that mock the legacy route table."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import qwen4_family as q4  # noqa: E402


class HipRoute(unittest.TestCase):
    def test_retired_selector_cannot_revive_lite_but_saved_runs_keep_their_route(self):
        for value in ("0", "1"):
            with self.subTest(value=value):
                main = {q4.QWEN4_ON_MAIN_ENV: value}
                saved = {**main, q4.SAVED_Q4LITE_ENV: "1"}
                for build in q4.BUILDS:
                    self.assertTrue(q4.uses_main_converter(build, "hip", env=main))
                    self.assertTrue(q4.uses_standalone_host(build, "hip", env=saved))
                    with mock.patch.object(q4, "installed_engine_version", return_value="0.1.74"):
                        self.assertTrue(q4.vision_ready(build, "hip", env=main))
                        self.assertFalse(q4.vision_ready(build, "hip", env=saved))
                    with mock.patch.object(q4, "installed_engine_version", return_value=q4.ENGINE_FEATURE_MIN["ram_reserve"]):
                        self.assertEqual(q4.ram_reserve_args(build, "hip", 4096, env=main), [])
                        self.assertEqual(q4.ram_reserve_args(build, "hip", 4096, env=saved), ["--ram-reserve-mib", "4096"])
