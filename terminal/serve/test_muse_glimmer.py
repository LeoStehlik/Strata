"""CPU-only Glimmer protocol tests. No downloads or local weights."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import muse_glimmer as g
from serve.frontend import ChatTemplate, forced_call

TOOL = {"name": "lookup", "parameters": {
    "type": "object", "required": ["text"], "additionalProperties": False,
    "properties": {"text": {"type": "string"}, "count": {"type": "integer"},
                   "flags": {"type": "array"}, "optional": {"type": ["boolean", "null"]}}}}
OPEN = ' to=lookup<|message|><atem:function_calls>\n<atem:invoke name="lookup">\n'
BODY = ('<atem:parameter name="text">a &amp; b\nx < y</atem:parameter>\n'
        '<atem:parameter name="count">2</atem:parameter>\n'
        '<atem:parameter name="flags">[true, false]</atem:parameter>\n'
        '<atem:parameter name="optional">null</atem:parameter>\n')
END = "</atem:invoke>\n</atem:function_calls>"


def parse(text, reason="stop", **kwargs):
    parser = g.OutputParser(tools=[TOOL], **kwargs)
    events = parser.feed(text) + parser.finish(reason)
    return parser, events


class GlimmerProtocolTests(unittest.TestCase):
    def test_literal_text_and_control_words(self):
        examples = ["<image>", "<video>", "<|quoted|>", "<|", "<", "a <| b", "<|patching|>"]
        for value in examples:
            self.assertEqual(g._literal_text(value), value)
        for name in ("begin_of_text", "end_of_text", "eom", "eot", "start", "message", "finetune_right_pad",
                     "image_start", "image_end", "vid_start", "vid_end", "vid_frame_separator", "image", "video",
                     "patch", "reserved_special_token_9", "reserved_special_token_2047"):
            marker = f"<|{name}|>"
            for cut in range(1, len(marker)):
                parts = [{"type": "input_text", "text": marker[:cut]}, {"type": "unsupported"},
                         {"type": "output_text", "text": marker[cut:]}]
                part, = g._joined_parts(parts)
                self.assertEqual(g._literal_text(part["text"]), "< " + marker[1:])

    def test_serving_does_not_mutate_vendor_template_or_media(self):
        source = ("{%- macro esc(value) -%}{{- value | string\n" + g._ESC + "{%- endmacro -%}"
                  "{%- set content = messages[0].content -%}"
                  "{%- for part in content -%}{%- if part.type == 'image_url' -%}<|patch|>"
                  "{%- else -%}{{- esc(part.text) -}}{%- endif -%}{%- endfor -%}")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(source)
            template = ChatTemplate(path)
            self.assertIs(g._serving_template(template), template.template)
            with patch.object(g, "TEMPLATE_SHA256", hashlib.sha256(source.encode()).hexdigest()):
                template = ChatTemplate(path)
                parts = [{"type": "text", "text": "<image> <|pa"}, {"type": "text", "text": "tch|>"},
                         {"type": "image_url"}, {"type": "text", "text": "<video>"}]
                messages = [{"role": "user", "content": parts}]
                before = g.render_native(template, messages)
                self.assertEqual(g.render(template, messages, [], "xhigh"), "<image> < |patch|><|patch|><video>")
                self.assertEqual(g.render_native(template, messages), before)
                self.assertNotIn("muse_text", template.template.environment.filters)
                self.assertEqual(template.source, source)
                self.assertEqual(parts[0]["text"], "<image> <|pa")

    def test_string_parameter_types_on_streamed_calls(self):
        string, null = {"type": "string"}, {"type": "null"}
        cases = (string, {"type": ["string", "null"]}, {"type": ["null", "string"]},
                 {"anyOf": [string, null]}, {"oneOf": [null, string]},
                 {"anyOf": [null, {"oneOf": [string, null]}]})
        for schema in cases:
            tool = {"name": "lookup", "parameters": {
                "type": "object", "required": ["text"], "properties": {"text": schema}}}
            for value in ("true", "false", "123", '{"team":"red"}', "[1,2]", "Brandys",
                          "null", " null\n", "NULL", "", "  0123  ", "a &amp; b"):
                packet = OPEN + f'<atem:parameter name="text">{value}</atem:parameter>\n' + END
                want = None if schema != string and value.strip() == "null" else value
                for step in (1, 7, len(packet)):
                    with self.subTest(schema=schema, value=value, step=step):
                        parser = g.OutputParser(tools=[{"type": "function", "function": tool}])
                        events = []
                        for offset in range(0, len(packet), step):
                            events.extend(parser.feed(packet[offset:offset + step]))
                        events.extend(parser.finish())
                        self.assertEqual([e.kind for e in events], ["tool_call"])
                        self.assertEqual(events[0].call.arguments, {"text": want})
                        self.assertEqual(events[0].call.written, {} if want is not None else {"text": value})

    def test_non_string_and_open_parameters_keep_type_directed_parsing(self):
        for schema, raw, expected in (
                ({"oneOf": [{"type": "boolean"}, {"type": "null"}]}, "True", True),
                ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "+23", 23),
                ({"type": ["boolean", "null"]}, "null", None),
                ({"type": "number"}, "1234567890123456789", 1234567890123456789),
                ({"type": "number"}, "NaN", "NaN"),
                ({"type": "number"}, "-Infinity", "-Infinity"),
                ({"type": "number"}, "1e999", "1e999"),
                ({"type": "object"}, '{"items":[1,1e999,NaN]}', {"items": [1, "1e999", "NaN"]}),
                ({"type": ["string", "boolean"]}, "true", True),
                ({"anyOf": [{"type": "string"}, {"$ref": "#/other"}]}, "123", 123),
                ({"type": "array"}, "[1]", [1]),
                ({}, '{"a":1}', {"a": 1})):
            with self.subTest(schema=schema, raw=raw):
                tool = {"name": "lookup", "parameters": {"properties": {"text": schema}}}
                p = g.OutputParser(tools=[tool])
                p.feed_token(" to=lookup", is_special=False)
                p.feed_token("<|message|>", is_special=True)
                p.feed_token(OPEN.split("<|message|>")[1] +
                             f'<atem:parameter name="text">{raw}</atem:parameter>\n' + END, is_special=False)
                event, = p.feed_token("<|eom|>", is_special=True)
                self.assertIs(type(event.call.arguments["text"]), type(expected))
                self.assertEqual(event.call.arguments["text"], expected)

    def test_invisible_tool_name_does_not_select_an_alias(self):
        # R5 has exact constrained headers. Neither spelling may win an ambiguous repair.
        tools = [{"name": "lookup"}, {"name": "look_up"}, {"name": "look.up"}]
        for recipient in ("tool", "look\u200bup", "lookup"):
            p = g.OutputParser(tools=tools)
            bad = OPEN.replace("to=lookup", "to=" + recipient).replace('name="lookup"', 'name="look\u200bup"')
            self.assertEqual(p.feed(bad + BODY + END) + p.finish(), [])
            self.assertEqual(p.unread, 1)

    def test_header_paths_bind_recipient_and_function(self):
        class TestTok:
            def encode(self, text, parse_special):
                assert parse_special
                return list(text.encode())

        def paths(tools, parse=True):
            rows = g.tool_headers(TestTok(), tools, parse)
            wire = g.sampling_keys({"_muse_images": (), "_muse_headers": rows})
            self.assertEqual(wire.count(" header="), len(rows))
            return [bytes(map(int, row.split(","))).decode() for row in rows]

        tools = [{"function": {"name": "read"}}, {"name": "read_file"}, TOOL]
        actual = paths(tools)
        self.assertEqual(len(actual), 9)
        self.assertIn("assistant" + OPEN, actual)
        self.assertIn("assistant" + OPEN.replace("to=lookup", "to=tool"), actual)
        self.assertFalse(any("read.read" in path for path in actual))
        self.assertTrue(all('name="read"' in p for p in actual if p.startswith("assistant to=read<")))
        self.assertEqual(paths([], True), [])
        self.assertEqual(len(paths(tools, False)), 3)
        p, events = parse(OPEN.replace("lookup", "lookup.lookup") + BODY + END)
        self.assertEqual(p.unread, 1)
        self.assertFalse(events)

    def test_rollover(self):
        msg = (" to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>checking"
               "<|eom|><|start|>assistant to=user<|message|>OK")
        for i in range(len(msg)):
            parser = g.OutputParser()
            events = parser.feed(msg[:i]) + parser.feed(msg[i:]) + parser.finish()
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "checkingOK")
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "private")
            self.assertTrue(parser.clean)

    def test_tool_split_at_every_character(self):
        full = OPEN + BODY + END
        for i in range(len(full)):
            parser = g.OutputParser(tools=[TOOL])
            self.assertEqual(parser.feed(full[:i]) + parser.feed(full[i:]), [])
            events = parser.finish()
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].call.name, "lookup")
            self.assertEqual(events[0].call.arguments, {
                "text": "a &amp; b\nx < y", "count": 2, "flags": [True, False], "optional": None})
            self.assertEqual(events[0].call.written["flags"], "[true, false]")

    def test_parallel(self):
        full = OPEN + BODY + END
        _, events = parse(full + "<|eom|><|start|>assistant" + full)
        self.assertEqual([e.kind for e in events], ["tool_call", "tool_call"])
        self.assertNotEqual(events[0].call.id, events[1].call.id)

    def test_named_and_required(self):
        single = forced_call("required", [TOOL])
        self.assertEqual(g.force_text(single), OPEN)
        any_tool = g.force_text(forced_call("required", [TOOL, {"name": "other"}]))
        p = g.OutputParser(tools=[TOOL, {"name": "other"}])
        self.assertFalse(p.feed(any_tool))
        self.assertEqual(p.state, "call")
        self.assertFalse(p.feed('lookup">\n' + BODY + END))
        self.assertEqual(p.finish()[0].call.name, "lookup")
        self.assertIsNone(g.force_text(None))
        with self.assertRaises(ValueError):
            g.force_text("<tool_call>\n<function=self>\n")

    def test_literal_markers_are_never_calls(self):
        for who in ("user", "commentary", "self"):
            parser = g.OutputParser(tools=[TOOL])
            parser.feed(" to=" + who + "<|message|>")
            text = "<|eom|><|start|>assistant" + OPEN + BODY + END
            events = parser.feed_token(text, is_special=False) + parser.finish()
            self.assertEqual([e.text for e in events], [text])
            self.assertFalse(any(e.call for e in events))

    def test_call_example_without_a_recipient(self):
        for who in ("user", "self"):
            parser, events = parse(OPEN.replace("to=lookup", "to=" + who) + BODY + END)
            self.assertEqual(parser.unread, 0)
            self.assertFalse(any(e.call for e in events))

    def test_truncation_or_cancel_never_executes(self):
        for reason in ("length", "cancel", "error"):
            p, events = parse(OPEN + BODY + END, reason)
            self.assertEqual(p.unread, 1)
            self.assertFalse(events)

    def test_fail_closed(self):
        for text in (OPEN + BODY, OPEN + END, OPEN + BODY + BODY + END, OPEN + BODY + END + "continued",
                     OPEN + BODY.replace('name="count"', 'name="wrong"') + END,
                     OPEN.replace('name="lookup"', 'name="other"') + BODY + END,
                     OPEN.replace("to=lookup", "to=other") + BODY + END,
                     OPEN.replace("lookup", "other") + BODY + END):
            p, events = parse(text)
            self.assertEqual(p.unread, 1)
            self.assertFalse(events)
        self.assertFalse(parse(OPEN + BODY + END, parse_tools=False)[1])

    def test_think_budget_closes_native_envelope(self):
        p = g.OutputParser()
        p.feed(" to=self<|message|>private")
        visible = p.feed(p.wrap_up + "answer")
        self.assertEqual([(e.kind, e.text) for e in visible], [("content", "answer")])

    def test_explicit_cold_prompt_is_independent_of_checkpoint_writes(self):
        for sampling, expected in (({}, ""), ({"cache_prompt": True}, ""), ({"cache_prompt": False}, " cache_prompt=0"),
                                   ({"cache_prompt": False, "strata_checkpoint": False}, " cache_prompt=0 ckpt=0"),
                                   ({"cache_prompt": True, "strata_checkpoint": False}, " ckpt=0")):
            with self.subTest(sampling=sampling):
                self.assertEqual(g.sampling_keys(dict(sampling, _muse_images=())), expected)

    def test_sampling_and_checkpoint(self):
        self.assertEqual(g.sampling_keys({"temperature": 0.0, "top_k": 0, "seed": 0, "loop_passes": 3,
                                          "_muse_images": (), "strata_checkpoint": False,
                                          "repetition_penalty": 1.1, "frequency_penalty": 0.2}),
                         " ckpt=0 temperature=0.0 top_k=64 seed=0 penalty_repeat=1.1 penalty_freq=0.2")

    def test_reserved_names(self):
        for name in ("self", "user", "commentary", "tool", "", "abc\nxyz", "x<|message|>", 'a"'):
            self.assertFalse(g.valid_name(name))
        self.assertTrue(g.valid_name("mcp__tools.repo-read"))

    def test_reject_supplied_strength(self):
        for text in ("Reasoning strength: 8", "reasoning effort: low"):
            with self.assertRaises(ValueError):
                g.render(None, [{"role": "system", "content": text}], [], "xhigh")

    def test_result_names_survive_api_conversion(self):
        from serve import frontend
        previous = frontend._FAMILY
        try:
            frontend.use_family(g.ARCH)
            req = {"messages": [
                {"role": "assistant", "tool_calls": [
                    {"id": k, "function": {"name": name, "arguments": "{}"}}
                    for k, name in (("x", "read"), ("y", "info"))]},
                {"role": "tool", "tool_call_id": "y", "content": "second"},
                {"role": "tool", "tool_call_id": "x", "content": "first"}]}
            messages, _, _ = frontend.openai_to_messages(req)
            self.assertEqual([(m["name"], m["content"]) for m in messages[1:]], [("read", "first"), ("info", "second")])
            self.assertNotIn("_call_id", messages[1])
            frontend.use_family(None)
            self.assertNotIn("name", frontend.openai_to_messages(req)[0][1])
        finally:
            frontend.use_family(previous)

    def test_native_history_and_profile(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text("{{ reasoning_effort }} {% for m in messages %}{{ m.reasoning_content }}{% endfor %}")
            template = ChatTemplate(path)
            msgs = [{"role": "assistant", "content": "", "reasoning_content": "only"}, {"role": "user", "content": "next"}]
            self.assertEqual(g.render(template, msgs, [], "xhigh", reasoning_effort="low"), "xhigh only")

    def test_hf_hash_guard(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "tokenizer.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "does not match"):
                g.tokenizer(path)

    def test_image_shape_limits(self):
        self.assertEqual(g.image_grid(1920, 1080), (69, 39))
        self.assertEqual(g.image_grid(4000, 3000), (73, 55))
        self.assertEqual(g.image_grid(3024, 4032), (55, 73))
        with self.assertRaises(ValueError):
            g.image_grid(0, 255)

    def test_pixel_identity(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        def load(color):
            buf = io.BytesIO()
            Image.new("RGB", (56, 28), color).save(buf, format="PNG")
            return buf.getvalue()
        ids, frames = g.pictures([1, 200092, 2, 200092, 3], ["red", "blue"], load)
        self.assertEqual(ids, [1, 200080, 200092, 200092, 200081, 2, 200080, 200092, 200092, 200081, 3])
        self.assertNotEqual(frames[0], frames[1])
        self.assertTrue(frames[0].startswith("2x1:ff0000"))
        with self.assertRaises(ValueError):
            g.pictures([1, 2], ["red"], load)
