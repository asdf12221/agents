"""Protocol shared by the GT span audit, generator and report."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ..d5_replay.legacy import compute_message_token_spans, render_chat
from ..d5_replay.cache import Span
from ..d5_replay.protocol import fingerprint

AGE = 4096
PROTOCOL = "gt-repair-v1"


@dataclass(frozen=True)
class Prompt:
    # The *only* input to the repair engine. No answers, alternate prompt, row ID or type.
    tokens: tuple[int, ...]
    start: int
    end: int

    @property
    def span(self):
        return Span(self.start, self.end, 1.0)

    @property
    def suffix(self):
        return len(self.tokens) - 1 - self.end

    def validate(self):
        if not 0 < self.start < self.end < len(self.tokens):
            raise ValueError("the GT span must be internal and leave a final query token")


def encode(tok, messages, tools, start, count):
    """Map an annotated block of messages to a single contiguous token interval.

    Check deletion in *token space* against a fresh rendering of those same messages
    minus the annotated block. Never infer a span from the paired clean history.
    """
    if (type(start) is not int or type(count) is not int or count <= 0 or
            not 0 < start < start + count < len(messages)):
        raise ValueError("invalid GT insert_idx or injection_len")
    stop = start + count
    ids, bounds = compute_message_token_spans(tok, messages, tools)
    left, right = bounds[start][0], bounds[stop - 1][1]
    prompt = Prompt(tuple(ids), left, right)
    prompt.validate()
    shortened = messages[:start] + messages[stop:]
    text = render_chat(tok, shortened, tools)
    removed = tuple(tok(text, add_special_tokens=False)["input_ids"])
    if prompt.tokens[:left] + prompt.tokens[right:] != removed:
        raise ValueError("GT token boundary failed deletion check, refusing approximate alignment")
    return prompt, removed, shortened


def prepare_input(tok, row):
    info = (row.get("source_span") or {}).get("rule_params") or {}
    try:
        prompt, removed, after = encode(tok, row["polluted_context"],
                                        row.get("current_tools") or row.get("tools") or None,
                                        info.get("insert_idx"), info.get("injection_len"))
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid event at {row.get('id', '?')}: {exc}") from exc
    # This is a validation of a dataset invariant, never a search or fallback.
    if after != row["original_context"]:
        raise ValueError(f"invalid clean pair at {row['id']}")
    return prompt, removed


def record_input(prompt, removed):
    return dict(prompt_hash=fingerprint(prompt.tokens), deleted_hash=fingerprint(removed),
                prompt_tokens=len(prompt.tokens), gt_start=prompt.start, gt_end=prompt.end,
                suffix=prompt.suffix)


class Arm(NamedTuple):
    name: str
    schedule: str  # where to recompute, 'none' means decode only
    during: str
    after: str


def arm(name, policy, where="tail"):
    return Arm(name, where, policy, policy)


BASE = (
    arm("vanilla", "zero", "none"), arm("delete_gt", "zero", "none"),
    arm("decode", "phase", "none"), arm("sham", "zero"), arm("tail", "phase"),
)
PREVIOUS = (
    Arm("sham_decode", "tail", "zero", "phase"), Arm("restore", "tail", "phase", "zero"),
    arm("qk_decode", "qk", "none"), Arm("qk_sham_decode", "tail", "zero", "qk"),
    Arm("qk_restore", "tail", "qk", "zero"), arm("qk_tail", "qk"),
    arm("eligible_fixed", "eligible"), arm("gentle", "gentle"),
)
MASS = (arm("mass", "mass"), arm("shape", "shape"), arm("guard", "guard"),
        arm("phase_guard", "phase_guard"), arm("mean_guard", "mean_guard"),
        arm("quarter", "quarter"), arm("hard_tail", "hard"), arm("masked_tail", "masked_phase"))
WINDOW = (
    arm("native_tail", "phase", "native"), arm("early", "phase", "early"),
    arm("split", "phase", "split"), arm("uniform", "phase", "uniform"),
    arm("read", "phase", "read"), arm("write", "phase", "write"),
    arm("path", "phase", "path"), arm("path_sham", "zero", "path"),
    arm("full", "phase", "full"),
)
ALL = BASE + PREVIOUS + MASS + WINDOW
SUITES = ("pilot", "mass", "window", "previous", "all")


def arms(suite):
    if suite == "pilot":
        # Short histories collapse to a shared replay and are only decoded once per policy.
        return BASE + tuple(a for a in ALL if a.name in {
            "restore", "qk_tail", "gentle", "mass", "guard", "mean_guard",
            "early", "uniform", "path", "path_sham", "full"})
    return {"mass": BASE + MASS, "window": BASE + WINDOW,
            "previous": BASE + PREVIOUS, "all": ALL}[suite]


def policies(a, qk_age):
    def resolve(policy):
        if policy == "eligible":
            policy = "phase" if qk_age else "zero"
        if policy == "qk":
            return ("phase", qk_age) if qk_age else ("zero", 0)
        return policy, 0 if policy == "zero" else AGE

    return resolve(a.during), resolve(a.after)
