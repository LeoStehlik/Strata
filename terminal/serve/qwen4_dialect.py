"""Qwen4-35B-A3B's chat protocol, as serve needs it (the template is tests/data/qwen4/chat_template.jinja = tokenizer-compat/chat_template.jinja of the HF repo).

What differs from the Qwen3.8-Flash-Next template serve already knows (checked by tools/qwen4_tok_intake.py against the reference encoder and the owner's BF16
transcripts: every prompt token count equal, 8 turns up to 55,708 tokens):

  * Effort words are `xhigh`, `high`, `low`, `off` (default `high`).  The template writes `Reasoning effort is set to <word>.` as the whole system header and raises on
    anything else: `medium` and `max` are errors, and `enable_thinking=false` with a level other than `off` (or `enable_thinking=true` with `off`) is an error.
    Flash-Next's map sends `high` to `xhigh` and `medium` to `medium`: both are wrong here (`EFFORT` below is the Qwen4 map).
  * Thinking ON ends the generation prompt with `<think>` (no newline), OFF with `<think></think>`.  History turns are `<think>REASONING</think>CONTENT` with no newlines;
    with `reasoning_effort` off and no reasoning the turn is `<think></think>CONTENT`.
  * `preserve_thinking` (default true) keeps the reasoning of earlier turns; false keeps only the reasoning on and after the last user turn.
  * Tool calls are the Qwen3-coder XML serve's OutputParser already reads (`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`);
    a tool result is its own turn `<|im_start|>tool\\n...\\n<|im_end|>`, not a user turn with `<tool_response>`.
  * Stop ids: <|im_end|> 248046 and <|endoftext|> 248044.  Sampling defaults: thinking temperature 1.0 / top_p 0.95 / top_k 20; non-thinking 0.7 / 0.8 / 20 with presence penalty 1.5.
"""
from __future__ import annotations

import hashlib
import threading
from typing import NamedTuple

SIGNATURE = "Reasoning effort is set to"            # the system header every Qwen4 prompt starts with (template source)
EFFORTS = ("xhigh", "high", "low", "off")
EOS_IDS = (248046, 248044)                          # <|im_end|>, <|endoftext|>
THINK_ID, THINK_END_ID = 248068, 248069
TOOL_CALL_ID, TOOL_CALL_END_ID = 248058, 248059
SAMPLING_THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
SAMPLING_NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}

#: a client's word -> the template's `reasoning_effort` (None: thinking off)
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def is_qwen4_template(source: str) -> bool:
    """True for the Qwen4 template: the effort header and the Qwen3-coder tool-call form together."""
    return SIGNATURE in source and "<function={function-name}>" in source


# Normalized text of the vendor's tokenizer-compat template and the equivalent
# template shipped inside the Q4_K_XL GGUF (different generation-mask markup).
_SEGMENT_TEMPLATES = {
    "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f",
    "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78",
}


def uses_reference_segments(source: str) -> bool:
    """Only substitute the vendor encoder for templates it implements exactly."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest() in _SEGMENT_TEMPLATES


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the template kwargs.  Off is `enable_thinking=False` (the template maps it to `off`)."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use off, low, high or xhigh")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def template_kwargs(kwargs: dict) -> dict:
    """Request kwargs (possibly raw `chat_template_kwargs`) made safe for the template: an unknown or conflicting pair would make it raise.
    `reasoning_effort: off` becomes `enable_thinking: False`; `enable_thinking: False` wins over a level; `medium` / `max` are mapped like a client word."""
    out = dict(kwargs or {})
    eff = out.get("reasoning_effort")
    if eff is not None:
        key = str(eff).strip().lower()
        level = EFFORT.get(key, "high")
        if level is None:
            out.pop("reasoning_effort")
            out["enable_thinking"] = False
        else:
            out["reasoning_effort"] = level
    if out.get("enable_thinking") is False:
        out.pop("reasoning_effort", None)
    elif out.get("enable_thinking") is True and out.get("reasoning_effort") == "off":
        out.pop("reasoning_effort")
    return out


def thinking_enabled(kwargs: dict) -> bool:
    """Does the rendered generation prompt end inside `<think>` (the parser then starts in reasoning)?  Off is `enable_thinking=False` or `reasoning_effort='off'`."""
    kw = kwargs or {}
    return kw.get("enable_thinking") is not False and str(kw.get("reasoning_effort")).lower() != "off"


def output_markers(tok):
    """The vendor's four structural tags are single vocabulary items (their spelling in data is ordinary BPE)."""
    markers = {}
    for text in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
        ids = tok.encode(text, parse_special=True)
        if len(ids) != 1 or tok.decode(ids) != text:
            return {}
        markers[ids[0]] = text
    return markers


class _Prompt(NamedTuple):
    segments: list[tuple[str, bool]]
    ends: list[int]
    ids: list[int]


class PromptEncoder:
    """Encode Qwen's protocol segments separately and reuse complete segments from recent conversations."""

    def __init__(self, tok, keep=4):
        from serve.qwen4_protocol import Qwen4ChatEncoder

        self.protocol = Qwen4ChatEncoder(self)
        self.tok = tok
        self.keep = keep
        self.entries = []
        self.lock = threading.Lock()

    def tokenize_segment(self, text, *, allow_special=False):
        # Strata normally recognizes USER_DEFINED tags even with parse_special=False.
        # The model's data segments treat all token spellings as ordinary text.
        if allow_special:
            return self.tok.encode(text, parse_special=True)
        return self.tok.encode(text, parse_special=False, plain=((0, len(text)),))

    def encode(self, messages, tools, kwargs, *, store=True, stop_at=None):
        controls = template_kwargs(kwargs)
        options = {k: controls[k] for k in ("reasoning_effort", "enable_thinking", "preserve_thinking")
                   if k in controls}
        parts = self.protocol.encode(messages, tools, add_generation_prompt=controls.get("add_generation_prompt", True),
                                     **options)
        segments = []
        for part in parts:
            text = part.text
            if stop_at and stop_at in text:
                segments.append((text.partition(stop_at)[0], part.allow_special))
                break
            segments.append((text, part.allow_special))

        with self.lock:
            entries = self.entries
        best, count = None, 0
        for entry in entries:
            common = 0
            for old, new in zip(entry.segments, segments):
                if old != new:
                    break
                common += 1
            if common > count:
                best, count = entry, common

        ends = best.ends[:count] if best else []
        ids = best.ids[:ends[-1]] if ends else []
        for text, special in segments[count:]:
            ids.extend(self.tokenize_segment(text, allow_special=special))
            ends.append(len(ids))
        if store:
            # Several clients share this encoder. Replace a conversation only when
            # this request actually continues most of its previous token prefix.
            replaced = best if best and 2 * best.ends[count - 1] > len(best.ids) else None
            with self.lock:
                others = [entry for entry in self.entries if entry is not replaced]
                self.entries = [_Prompt(segments, ends, ids.copy()), *others[:self.keep - 1]]
        return ids

    def forget(self, ids):
        with self.lock:
            self.entries = [entry for entry in self.entries if entry.ids != ids]
