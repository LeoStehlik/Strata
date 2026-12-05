import unittest
from unittest.mock import Mock
from serve.loop_modes import LoopModes


class LoopModeTest(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.original = ["--max-context", "262144", "--loop-adapter", "weights", "--loop-passes", "2",
                         "--conversation-spill-dir", "/data/two", "--loop-cd-omega", "0.1", "--loop-coda",
                         "universal", "--loop-cd-thinking", "--loop-cd-think-ids", "248068", "248069"]
        self.engine.spawn = ("strata", self.original, "cwd", "log", {}, False, None)
        self.modes = LoopModes({
            "quick": {"passes": 1, "thinking": "off"},
            "normal": {"passes": 1, "thinking": "xhigh"},
            "coding": {"passes": 2, "thinking": "xhigh"},
            "lab": {"passes": 3, "thinking": "xhigh"},
        }, "coding", self.engine)

    def test_select_quick_and_return_to_default(self):
        self.assertEqual(self.modes.count({"model": " QUICK "}), 1)
        self.modes.select(self.engine, 1)
        self.assertEqual(self.engine.spawn[1], ["--max-context", "262144", "--conversation-spill-dir", "/data/two-1p"])
        self.modes.select(self.engine, 1)
        self.engine.unload.assert_called_once()
        self.modes.select(self.engine, 3)
        self.assertIn("/data/two-3p", self.engine.spawn[1])
        self.assertEqual(self.engine.spawn[1][self.engine.spawn[1].index("--loop-passes")+1], "3")
        self.modes.select(self.engine, 2)
        self.assertEqual(self.original, self.engine.spawn[1])

    def test_two_quick_entries_override_opposite_client_efforts_without_reloading(self):
        kwargs = {"reasoning_effort": "xhigh"}
        self.modes.apply_thinking({"model": "quick"}, kwargs)
        self.assertEqual(kwargs, {"enable_thinking": False})
        self.modes.apply_thinking({"model": "normal"}, kwargs)
        self.assertEqual(kwargs, {"enable_thinking": True, "reasoning_effort": "xhigh"})
        for model in ("quick", "normal"):
            self.modes.select(self.engine, self.modes.count({"model": model}))
        self.engine.unload.assert_called_once()

    def test_default_and_experimental_force_xhigh(self):
        for req in ({}, {"model": "coding"}, {"model": "lab"}):
            kwargs = {"enable_thinking": False}
            self.modes.apply_thinking(req, kwargs)
            self.assertEqual(kwargs, {"enable_thinking": True, "reasoning_effort": "xhigh"})

    def test_pass_validation_uses_requested_preset_before_engine_switch(self):
        self.assertEqual(self.modes.current, 2)
        self.modes.validate_passes({"model": "lab", "loop_passes": 3})
        self.modes.validate_passes({"model": "quick"})
        for value in (1, 2, True):
            with self.assertRaisesRegex(ValueError, "selected model uses 3"):
                self.modes.validate_passes({"model": "lab", "loop_passes": value})

    def test_busy_or_failed_unload_preserves_previous_mode(self):
        self.engine.unload.side_effect = RuntimeError("wait")
        with self.assertRaises(RuntimeError):
            self.modes.select(self.engine, 3)
        self.assertEqual(self.modes.current, 2)
        self.assertEqual(self.engine.spawn[1], self.original)

    def test_refuse_ambiguous_names_or_invalid_configuration(self):
        for mapping in ({"coding": {"passes": 1}}, {"lab": {"passes": 3}, "LAB": {"passes": 1}},
                        {"x": {"passes": True}}, {"x": {"passes": 4}}, {"x": {"passes": 1, "thinking": "bad"}}):
            with self.assertRaises(ValueError):
                LoopModes(mapping, "coding", self.engine)
