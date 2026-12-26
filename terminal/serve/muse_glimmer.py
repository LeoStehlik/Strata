"""Muse Glimmer 1.5 packed INT4 on Strata's single-slot HIP worker."""
from __future__ import annotations

import datetime
from functools import lru_cache
import hashlib
import html
import io
import math
import re
from pathlib import Path

from serve.frontend import Event, ToolCall, _SKIP, coerce_value, declared_type

ARCH = "muse_glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")
CONTROL = {200022: "<|start|>", 200023: "<|message|>", 200007: "<|eom|>"}
STOP = {200001, 200008}
TOKENIZER_SHA256 = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
TEMPLATE_SHA256 = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"


def is_muse(cfg):
    return cfg.get("arch") == ARCH


def tokenizer(path: Path):
    import strata_tokenizer as st
    for name, digest in (("tokenizer.json", TOKENIZER_SHA256), ("chat_template.jinja", TEMPLATE_SHA256)):
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} does not match the supported Muse Glimmer 1.5 release")
    return st.Tokenizer.from_hf(path / "tokenizer.json", pre="gpt-4o",
                                special_ids={"bos": 200000, "eos": 200008, "eot": 200008})


# #11300. Only the pinned tokenizer defines these markers. Bare image
# and video tags in source files never become image placeholders here.
_CONTROL_TEXT = re.compile(
    r"<\|(?:begin_of_text|end_of_text|eom|eot|start|message|finetune_right_pad|image_start|image_end|"
    r"vid_start|vid_end|vid_frame_separator|image|video|patch|reserved_special_token_[0-9]+)\|>")
_ESC = """        | replace('<|', '< |')
        | replace('<image>', '< image>')
        | replace('<video>', '< video>') -}}"""
_PARTS = "for part in content -%}"


def _literal_text(text):
    return _CONTROL_TEXT.sub(lambda m: "< " + m[0][1:], text)


def _joined_parts(parts):
    """Escape adjacent text as one string even if a marker straddles parts."""
    pending = []
    for part in parts:
        kind = part.get("type", "")
        if kind in ("text", "input_text", "output_text"):
            pending.append(str(part.get("text", "")))
        elif kind in ("image", "input_image", "image_url", "video", "input_video", "video_url"):
            if pending:
                yield {"type": "text", "text": "".join(pending)}
                pending.clear()
            yield part
        # Like render_content, ignore unknown parts without breaking adjacent text.
    if pending:
        yield {"type": "text", "text": "".join(pending)}


@lru_cache(maxsize=1)
def _serving_template(template):
    """Adapt only the verified template in memory. Keep the vendor reference intact."""
    source = template.source
    if (hashlib.sha256(source.encode()).hexdigest() != TEMPLATE_SHA256 or
            source.count(_ESC) != 1 or source.count(_PARTS) != 1):
        return template.template
    env = template.template.environment.overlay()
    env.filters = dict(env.filters, muse_text=_literal_text, muse_parts=_joined_parts)
    source = source.replace(_ESC, "        | muse_text -}}")
    return env.from_string(source.replace(_PARTS, "for part in content | muse_parts -%}"))


def render_native(template, messages, tools=None, *, reasoning_effort="xhigh", current_date=None,
                  response_format=None, add_generation_prompt=True, preserve_text=False):
    # Strata usually drops empty assistant turns. In this protocol, doing
    # so also drops reasoning-only history and changes the preceding EOM.
    compiled = _serving_template(template) if preserve_text else template.template
    return compiled.render(messages=template._as_written(messages), tools=tools,
                           bos_token="<|begin_of_text|>", current_date=current_date,
                           reasoning_effort=reasoning_effort, response_format=response_format,
                           add_generation_prompt=add_generation_prompt)


def render(template, messages, tools, effort, **kwargs):
    if effort not in EFFORTS:
        raise ValueError("invalid muse_reasoning_effort")
    # Meta skips its effort line if the system message contains this directive.
    # A caller-controlled system prompt must not disable the profile setting.
    if messages and messages[0].get("role") in ("system", "developer"):
        content = messages[0].get("content", "")
        texts = [content] if isinstance(content, str) else [
            p.get("text", "") for p in (content or []) if isinstance(p, dict)]
        if re.search(r"reasoning (strength|effort):", "".join(texts), flags=re.I):
            raise ValueError("set Glimmer reasoning strength in the server profile, not the system message")
    for tool in tools or []:
        name = tool.get("function", tool).get("name", "")
        if not valid_name(name):
            raise ValueError("invalid or reserved Glimmer tool name")
    return render_native(template, messages, tools=tools, preserve_text=True,
                           current_date=datetime.date.today().isoformat(), reasoning_effort=effort,
                           response_format=kwargs.get("response_format"),
                           add_generation_prompt=kwargs.get("add_generation_prompt", True))


def valid_name(name):
    return (isinstance(name, str) and name not in ("self", "user", "commentary", "tool")
            and re.fullmatch(r"[\w.:-]{1,256}", name) is not None)


def force_text(force):
    if not force:
        return force
    if force == "<tool_call>\n":
        # More than one tool was offered. The generic "tool" recipient
        # forces a call while leaving selection of a declared name open.
        return ' to=tool<|message|><atem:function_calls>\n<atem:invoke name="'
    m = re.fullmatch(r"<tool_call>\n<function=([^>]+)>\n", force)
    if not m or not valid_name(m[1]):
        raise ValueError("invalid forced Glimmer tool")
    return f' to={m[1]}<|message|><atem:function_calls>\n<atem:invoke name="{m[1]}">\n'


# Only name attributes are escaped. A parameter body can be arbitrary code, SQL
# or text with literal XML entities. Do not pass it through an XML parser.
_CALL = re.compile(r'\s*<atem:function_calls>\s*<atem:invoke name="([^"\r\n]+)">'
                   r'(.*?)</atem:invoke>\s*</atem:function_calls>\s*', re.S)
_ARG = re.compile(r'\s*<atem:parameter name="([^"\r\n]+)">(.*?)</atem:parameter>', re.S)


class OutputParser:
    """Parse the native assistant envelope. Only special token IDs change channel."""

    wrap_up = wrap_up_short = "<|eom|><|start|>assistant to=user<|message|>"

    @classmethod
    def tool_call_openers(cls):
        return ("<atem:function_calls>",)

    def __init__(self, *, tools=None, parse_tools=True, **_):
        self.tools = {f.get("name"): f for t in (tools or []) if isinstance(t, dict)
                      for f in (t.get("function", t),)} if parse_tools else {}
        self.state, self.buf, self.recipient = "header", "", ""
        self.pending, self.notes, self.unread_names = [], [], []
        self.unread = self.rescued = self.refused = self.stray_think = 0
        self._partial = ""
        self._call_parts = []

    @property
    def clean(self):
        return not self._partial and not self.buf and self.state in ("reasoning", "content", "header")

    def _parse_call(self):
        m = _CALL.fullmatch("".join(self._call_parts))
        if not m:
            return None
        name, body = html.unescape(m[1]), m[2]
        if (not valid_name(name) or name not in self.tools or self.recipient not in (name, "tool")
                or "</atem:invoke>" in body or "<atem:invoke " in body):
            return None
        schema = self.tools[name].get("parameters") or {}
        props = schema.get("properties") or {}
        args, written, seen = {}, {}, set()
        pos = 0
        while pos < len(body):
            a = _ARG.match(body, pos)
            if not a:
                if body[pos:].strip():
                    return None
                break
            key, raw = html.unescape(a[1]), a[2]
            if key in seen or "<atem:parameter " in raw:
                return None
            if key not in props and schema.get("additionalProperties") is False:
                return None
            seen.add(key)
            declared = declared_type(props.get(key))
            # ATEM has no separate quoting for strings. Only the literal null
            # has special meaning for a nullable string (Strata #10918).
            if (isinstance(declared, list) and "string" in declared
                    and all(t in ("string", "null") for t in declared)):
                value = None if "null" in declared and raw.strip() == "null" else raw
            else:
                value = coerce_value(raw, declared, self.notes)
            if value is not _SKIP:
                args[key] = value
                if not isinstance(value, str):
                    written[key] = raw
            pos = a.end()
        if any(k not in args for k in schema.get("required") or []):
            return None
        return ToolCall(name, args, written=written)

    def _end(self, complete):
        out = []
        if self.state == "call":
            call = self._parse_call() if complete else None
            if call:
                out.append(Event("tool_call", call=call))
            else:
                self.unread += 1
                if len(self.unread_names) < 5 and self.recipient not in self.tools:
                    self.unread_names.append(self.recipient[:80])
        self._call_parts.clear()
        self.state, self.buf, self.recipient = "header", "", ""
        return out

    def feed_token(self, piece, *, is_special):
        if not piece:
            return []
        if is_special:
            if piece == "<|eom|>":
                return self._end(True)
            if piece == "<|start|>":
                return self._end(False)
            if piece == "<|message|>" and self.state == "header":
                m = re.fullmatch(r"(?:assistant)? to=([^\s<>]+)", self.buf)
                self.recipient = m[1] if m else ""
                self.buf = ""
                if self.recipient == "self":
                    self.state = "reasoning"
                elif self.recipient in ("user", "commentary"):
                    self.state = "content"
                elif self.recipient:
                    self.state = "call"
                else:
                    self.state = "discard"
                return []
            self.state, self.buf = "discard", ""
            return []
        if self.state in ("reasoning", "content"):
            return [Event(self.state, text=piece)]
        if self.state == "call":
            self._call_parts.append(piece)
        elif self.state == "header":
            self.buf += piece
            if len(self.buf) > 512:
                self.state, self.buf = "discard", ""
        return []

    def feed(self, text):
        """For server-inserted strings, possibly split across calls."""
        text, self._partial = self._partial + text, ""
        events = []
        while text:
            marker = next((s for s in CONTROL.values() if text.startswith(s)), None)
            if marker:
                events.extend(self.feed_token(marker, is_special=True))
                text = text[len(marker):]
            elif any(s.startswith(text) for s in CONTROL.values()):
                self._partial = text
                break
            else:
                n = text.find("<", 1)
                n = n if n >= 0 else len(text)
                events.extend(self.feed_token(text[:n], is_special=False))
                text = text[n:]
        return events

    def finish(self, reason="stop"):
        out = self.feed_token(self._partial, is_special=False)
        self._partial = ""
        return out + self._end(reason == "stop")


def image_grid(width, height, limit=4096):
    """Match the released processor's closest-aspect patch grid."""
    if min(width, height) <= 0:
        raise ValueError("Glimmer image is empty")
    x, y = width / 28, height / 28
    ratio = x / y
    if x * y > limit:
        y = math.sqrt(limit / ratio)
        x = y * ratio
    choices = [(w, h) for h in (math.ceil(y), math.floor(y)) for w in (math.ceil(x), math.floor(x))
               if w >= 1 and h >= 1 and w * h <= limit]
    if not choices:
        return tuple(max(1, min(round(n), limit)) for n in (x, y))
    return min(choices, key=lambda p: abs(p[1] / p[0] - height / width))


def pictures(ids, sources, load, cancel=None):
    from PIL import Image, ImageOps
    from serve.server_parts.base import PICTURE_FORMATS
    if ids.count(200092) != len(sources) or len(sources) > 32:
        raise ValueError("Glimmer image count or placeholder mismatch")
    out, frames, total, start = [], [], 0, 0
    for src in sources:
        if cancel is not None and cancel.is_set():
            raise ValueError("Glimmer image request cancelled")
        try:
            with Image.open(io.BytesIO(load(src)), formats=PICTURE_FORMATS) as image:
                if image.width * image.height > 64_000_000:
                    raise ValueError("Glimmer image exceeds the input pixel limit")
                frame = ImageOps.exif_transpose(image)
                w, h = image_grid(*frame.size)
                total += w * h
                if total > 8192:
                    raise ValueError("Glimmer accepts at most 8192 image patches per prompt")
                if frame.mode in ("RGBA", "LA") or "transparency" in frame.info:
                    rgba = frame.convert("RGBA")
                    frame = Image.new("RGB", rgba.size, "white")
                    frame.paste(rgba, mask=rgba.getchannel("A"))
                rgb = frame.convert("RGB").resize((w * 28, h * 28), Image.Resampling.LANCZOS)
                frames.append(f"{w}x{h}:{rgb.tobytes().hex()}")
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("could not decode the Glimmer image") from exc
        end = ids.index(200092, start)
        out.extend(ids[start:end])
        out.extend([200080] + [200092] * (w * h) + [200081])
        start = end + 1
    out.extend(ids[start:])
    return out, tuple(frames)


def tool_headers(tok, tools, parse_tools=True):
    """The native template repeats a tool's name in its recipient and invoke tag.

    Only the declared name or the template's generic 'tool' can introduce
    a call. A name from a previous turn cannot revive a disabled tool.
    """
    if not tools:
        return ()
    paths = ["assistant to=" + name + "<|message|>" for name in ("self", "user", "commentary")]
    names = {t.get("function", t)["name"] for t in tools} if parse_tools else set()
    for name in sorted(names):
        if not valid_name(name):
            raise ValueError("invalid or reserved Glimmer tool name")
        call = f'<|message|><atem:function_calls>\n<atem:invoke name="{name}">\n'
        paths.extend(("assistant to=" + name + call, "assistant to=tool" + call))
    headers, count = [], 0
    for path in paths:
        ids = tok.encode(path, parse_special=True)
        count += len(ids)
        if count > 262144 or len(ids) > 4096:
            raise ValueError("Glimmer tool headers exceed the per-request limit")
        headers.append(",".join(map(str, ids)))
    return tuple(headers)


def sampling_keys(sampling):
    # The server supplies a tuple of encoded frames. HTTP JSON cannot set this flag.
    keys = []
    if sampling.get("cache_prompt") is False:
        keys.append(" cache_prompt=0")
    if sampling.get("strata_checkpoint") is False:
        keys.append(" ckpt=0")
    aliases = {"repetition_penalty": "penalty_repeat", "presence_penalty": "penalty_present",
               "frequency_penalty": "penalty_freq"}
    for field in ("temperature", "top_p", "min_p", "top_k", "seed", "penalty_last_n", *aliases):
        key = aliases.get(field, field)
        value = sampling.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if key == "top_k" and not 1 <= value <= 64:
                value = 64
            if key == "penalty_last_n" and value <= 0:
                value = 64
            keys.append(f" {key}={value}")
    keys.extend(" header=" + row for row in sampling.get("_muse_headers", ()))
    keys.extend(" image=" + frame for frame in sampling["_muse_images"])
    return "".join(keys)
