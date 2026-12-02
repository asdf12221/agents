"""Two-message COSMIC Board exchange and matched delivery-order ablation."""

from dataclasses import dataclass
import json
import re

from board import CRDTBoard, LWWBoard, Link, Observation, Query, make_link_id, merge_crdt
from runner import _ask_final, format_options, is_correct

ANSWERER_PROMPT = """You are the answerer. Use your own image. Send exactly one compact JSON object:
{"obs":[["object type","short distinctive visual evidence"]],"ask":"one short concrete question"}
Include 1–3 task-relevant observations, one physical object per row. Each row gets an ID A1, A2, A3 in order.
Use a simple singular type key (e.g. chair), and put color and location in the description, not in the key.
Example: {"obs":[["window","red curtain by desk"],["window","wood frame beside stove"]],"ask":"Which windows overlap, and do you see any additional ones?"}
Ask what the helper needs to verify in its own view. Cite A1/A2/A3 if useful. Never send option letters, an option list,
the original question, or an answer guess. You may independently describe objects you actually see.
For a shared-object task, describe visible candidates with distinctive landmarks and ask which are also visible.
For count, specify the target type and ask about overlap and additional instances. For distance/direction,
name the target or reference landmark in the ask, even if it also appears in an observation.
For a map, ask about a specific room region or relation.
No prose outside JSON."""

HELPER_PROMPT = """You are the helper. Read the board and inspect only your own image. Respond with compact JSON:
{"obs":[["object type","short distinctive visual evidence"]],"same_as":[["A1","H1"]],"reply":"short direct answer"}
List only new, relevant visual evidence (0–3 rows); your rows are H1, H2, H3 in that order.
Use simple singular type keys; distinguish instances in descriptions, not in type keys.
Explicitly link an Answerer ID to a Helper ID if they are the same physical object, using distinctive shared
details or landmarks. Never link just because the type or color matches. Use [] for no supported matches.
Example: {"obs":[["window","red curtain by desk"],["window","blue curtain near oven"]],"same_as":[["A1","H1"]],"reply":"One other window by the oven."}
Answer the specific request even if uncertain. Use relative positions between objects, not your view's
left/right as if it were the answerer's. Do not repeat your obs in reply; add only what answers the request.
No prose outside JSON."""

REQUEST_MODES = ("board_crdt_request", "board_lww_request")
ASK_ID = "Q-A1"


def _decode(raw):
    raw = re.sub(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", r"\1", raw, flags=re.S | re.I)
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


def _text(value, limit):
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split())
    return value if 0 < len(value) <= limit else ""


def _obs(data, agent):
    prefix = {"answerer": "A", "helper": "H"}[agent]
    if not isinstance(data, list):
        return [], False
    valid = len(data) <= 3
    observations = []
    for i, row in enumerate(data[:3], 1):
        if isinstance(row, list) and len(row) in (2, 3):
            key = _text(row[0], 32)
            desc = _text(row[1], 120)
            if re.fullmatch(r"[a-z][a-z0-9 _-]*", key.casefold()) and desc:
                loc = _text(row[2], 48) if len(row) == 3 else ""
                if re.fullmatch(r"(?:option\s+)?\(?[A-F]\)?[.:]?", loc, re.I):
                    loc = ""  # A is an option label, not a spatial location.
                    valid = False
                observations.append(Observation(f"{prefix}{i}", agent, key.casefold(), desc, loc))
                continue
        valid = False
    return observations, valid


def fallback_ask(sample, observations):
    """Recover task intent from the stem only; never read the answer, options or map."""
    stem = " ".join(sample.question.split()).rstrip("?")
    refs = ", ".join(o.dot for o in observations)
    if sample.task == "anchor_recognition":
        return (f"Which of {refs} do you also see? Give distinctive evidence." if refs
                else "Which distinctive objects and nearby landmarks are visible in your view?")
    if sample.task == "global_counting":
        match = re.search(r"number of (.+?) in the room$", stem, re.I)
        if match:
            return f"Which {match[1]} can you see, including overlaps and additional instances?"
    if sample.task == "relative_direction":
        match = re.search(r"\bdirection is (.+)$", stem, re.I)
        if match:
            return f"Where is {match[1]} relative to any shared landmarks?"
    if sample.task == "relative_distance":
        match = re.search(r"\b(nearest|closest|farthest|furthest)(?: away)? (?:to|from) (.+)$", stem, re.I)
        if match:
            extreme = "far" if match[1].casefold() in {"farthest", "furthest"} else "near"
            return f"What objects are far from {match[2]}?" if extreme == "far" else f"What objects are near {match[2]}?"
    if sample.task == "cognitive_mapping":
        return (f"What room layout or wall relationships can you add around {refs}?" if refs
                else "Which major objects share a wall, and which are across the room?")
    # Don't silently count a generic ask as a task-specific request on unsupported stems.
    raise ValueError(f"No option-independent request template for {sample.task}/{sample.sample_id}")


def _has_option_list(text, options):
    if re.search(r"\b(?:options|choices)\s*:|\b(?:option|choice)\s+[A-F]\b"
                 r"|\b[A-F][.)]\s+.*\b[B-F][.)]\s+", text, re.I):
        return True
    # Don't remove genuine visual facts just because one phrase also occurs in an option.
    choices = {v.strip().casefold() for v in options.values() if v.strip()}
    return len(choices) > 1 and all(
        re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text.casefold()) for v in choices
    )


@dataclass(frozen=True)
class RequestExchange:
    initial: CRDTBoard
    response: CRDTBoard
    raw_answerer: str
    raw_helper: str
    fallback_text: str
    diagnostics: dict

    def replay(self, crdt, reverse=False):
        parts = (self.response, self.initial) if reverse else (self.initial, self.response)
        if crdt:
            return merge_crdt(*parts)
        board = LWWBoard(scene_id=self.initial.scene_id)
        slots = {}
        for part in parts:
            batch = {}
            for o in part.active_observations().values():
                batch.setdefault(o.key, []).append(o)
            board.overwrite_count += len(slots.keys() & batch.keys())
            slots.update(batch)
            for link in part.links.values():
                board.add_or_update_link(link)
        board.obs_by_key = {f"{key}:{i}": o for key, group in slots.items() for i, o in enumerate(group)}
        # Hold the ask/reply lifecycle fixed: isolate arrival-order overwrite of observations.
        for query in (*self.initial.queries.values(), *self.response.queries.values()):
            board.add_or_update_query(query)
        return board


def collect_request(backend, sample):
    from author_dialogue import authors

    a_desc, h_desc = authors().get_two_agent_task_descriptions(f"{sample.task}/test-00000.parquet")
    a_prompt = f"Goal: {sample.answerer_goal}\n{a_desc.strip()}\nQuestion: {sample.question}"
    if sample.options:
        a_prompt += "\nPrivate options:\n" + format_options(sample.options)
    if sample.map_image_b64:
        a_prompt += "\nThe second image is the private candidate map."
    raw_a = backend.generate(ANSWERER_PROMPT, a_prompt, images=sample.images("answerer"),
                             max_tokens=256, metadata={"role": "board_request", "agent": "answerer",
                                                       "sample_id": sample.sample_id})
    a = _decode(raw_a)
    a_obs, a_obs_valid = _obs((a or {}).get("obs"), "answerer")
    visible = [o for o in a_obs if not _has_option_list(" ".join((o.key, o.desc, o.loc)), sample.options)]
    proposed_ask = _text((a or {}).get("ask"), 260)
    referenced = {i.upper() for i in re.findall(r"\bA\d+\b", proposed_ask, re.I)}
    ask_valid = (proposed_ask.endswith("?")
                 and not _has_option_list(proposed_ask, sample.options)
                 and bool(re.search(r"[a-zA-Z]", proposed_ask))
                 and referenced <= {o.dot for o in visible}
                 and proposed_ask.casefold() != " ".join(sample.question.split()).casefold()
                 and not re.search(r"\b(?:of the following|the correct option)\b", proposed_ask, re.I))
    fallback = "" if ask_valid else fallback_ask(sample, visible)
    query = Query(ASK_ID, "answerer", "helper", fallback or proposed_ask)
    initial = CRDTBoard(scene_id=sample.sample_id)
    for obs in visible:
        initial.add_observation(obs)
    initial.add_or_update_query(query)
    view = "\n".join(f"{o.dot} {o.key}: {o.desc}" + (f" @ {o.loc}" if o.loc else "")
                     for o in initial.active_observations().values())
    h_prompt = (f"Goal: {sample.helper_goal}\n{h_desc.strip()}\n"
                f"Board observations:\n{view or '(none)'}\nBoard ask: {query.question}")
    raw_h = backend.generate(HELPER_PROMPT, h_prompt, images=sample.images("helper"),
                             max_tokens=256, metadata={"role": "board_reply", "agent": "helper",
                                                       "sample_id": sample.sample_id})
    h = _decode(raw_h)
    h_obs, h_obs_valid = _obs((h or {}).get("obs"), "helper")
    links_in = (h or {}).get("same_as")
    reply = _text((h or {}).get("reply"), 260)
    response = CRDTBoard(scene_id=sample.sample_id)
    for obs in h_obs:
        response.add_observation(obs)
    a_ids, h_ids = {o.dot for o in visible}, {o.dot for o in h_obs}
    candidate_pairs = []
    if isinstance(links_in, list):
        for pair in links_in:
            if (isinstance(pair, list) and len(pair) == 2
                    and all(isinstance(v, str) for v in pair) and pair[0] in a_ids and pair[1] in h_ids):
                candidate_pairs.append(tuple(pair))
    pairs = set(candidate_pairs)
    accepted = [(a_id, h_id) for a_id, h_id in sorted(pairs)
                if sum(left == a_id for left, _ in pairs) == sum(right == h_id for _, right in pairs) == 1]
    for a_id, h_id in accepted:
        lid = make_link_id(a_id, h_id, "same_as")
        response.add_or_update_link(Link(lid, a_id, h_id, "same_as", "verified", "helper"))
    if reply:
        response.add_or_update_query(Query(ASK_ID, "answerer", "helper", query.question, "resolved", reply))
    return RequestExchange(initial, response, raw_a, raw_h, fallback, {
        "json_valid": [a is not None, h is not None],
        "patch_valid": [a is not None and set(a) == {"obs", "ask"} and a_obs_valid
                        and bool(visible) and len(a_obs) == len(visible) and ask_valid,
                        h is not None and set(h) == {"obs", "same_as", "reply"} and h_obs_valid
                        and isinstance(links_in, list) and len(links_in) == len(accepted) and bool(reply)],
        "request_delivered": True,
        "model_ask_accepted": bool(ask_valid),
        "reply_accepted": bool(reply),
        "answerer_obs": len(visible),
        "helper_obs": len(h_obs),
        "same_as_accepted": len(accepted),
        "same_as_rejected": len(links_in) - len(accepted) if isinstance(links_in, list) else 0,
        "request": query.question,
        "fallback_text": fallback,
    })


def score_request(backend, sample, exchange, mode):
    fwd = exchange.replay(mode == "board_crdt_request")
    rev = exchange.replay(mode == "board_crdt_request", reverse=True)
    text_fwd, text_rev = fwd.render_board(), rev.render_board()

    def readout(text, tag):
        return _ask_final(backend, sample, f"You see your own image.\n{text}", sample.images("answerer"), tag)

    pred = readout(text_fwd, mode)
    pred_reverse = pred if text_fwd == text_rev else readout(text_rev, mode + "_rev")
    active = fwd.active_observations()
    raw = (exchange.raw_answerer, exchange.raw_helper, exchange.fallback_text)
    return dict(sample_id=sample.sample_id, task=sample.task, mode=mode, gt=sample.answer,
                pred=pred, pred_reverse=pred_reverse, correct=is_correct(pred, sample.answer, sample.options),
                correct_reverse=is_correct(pred_reverse, sample.answer, sample.options),
                answer_flipped_on_reverse=pred != pred_reverse,
                order_state_identical=fwd.state_hash() == rev.state_hash(),
                board_forward=text_fwd, board_reverse=text_rev,
                lww_overwrites=getattr(fwd, "overwrite_count", 0),
                surviving_obs=len(active),
                rendered_pairs=sum(l.dot_a in active and l.dot_b in active for l in fwd.links.values()),
                comm_tokens=sum((len(m.encode("utf-8")) + 3) // 4 for m in raw),
                comm_words=sum(len(m.split()) for m in raw), rounds_used=1,
                patch_parse=exchange.diagnostics["patch_valid"], request_diagnostics=exchange.diagnostics)
