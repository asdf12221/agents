#!/usr/bin/env python3
"""Drop-In Plug-In Benchmark Over 4 Mainstream Agent Memory Libraries (BM25, Dense-RAG, Mem0, A-MEM).

Evaluates our Decoupled Three-Stage System as a ZERO-RETRAINING, black-box read-time plug-in
on top of 4 authentic mainstream memory libraries using 100% verbatim official prompts:
  1. `bm25`      : Exact Okapi BM25 lexical episodic memory
  2. `dense_rag` : Dense vector memory (`Qwen3-0.6B` L2-normalized local embeddings)
  3. `mem0`      : Official `mem0ai/mem0` (`USER_MEMORY_EXTRACTION_PROMPT` + `DEFAULT_UPDATE_MEMORY_PROMPT`
                   with live `ADD / UPDATE / DELETE / NONE` consolidation + write-time failure audit!)
  4. `amem`      : Official `agiresearch/A-mem` Zettelkasten memory graph (`analyze_content` +
                   `_evolution_system_prompt` + `networkx` semantic graph + `search_agentic` 1-hop retrieval!)

Evaluated apples-to-apples (EXACT same retrieved memory set `M_ret` per query!) across:
  - `--bench stale`    : Blind `test60` 20-session STALE haystack + matched `Valid-Control` (`IPA / SR / PR / VC`)
  - `--bench statemem` : Official `StateMemBench` `in_wrapper_subset` (`gold%` up, `drift%` down, `anti_trap`),
                         optionally comparing directly against official verbatim `StateMemWrapper`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
import transformers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.c8_d5.run_d3d5_aligned import load_model_with_caps
from experiments.c8_d5.run_thermoloop_v6_pure import MODEL_PATHS
from experiments.d5_replay.cache import Span
from experiments.d5_replay.legacy import collect_eos_ids
from experiments.d5_replay.protocol import save
from experiments.stale.bench_stage2_g3_refine import prompt_strict_pair
from experiments.stale.bench_stage2_training_free_gate import (
    build_self_audit_prompt,
    get_yes_no_token_ids,
    score_self_audit_batch,
)
from experiments.stale.biflow_v2_extractor import BiFlowV2Extractor, V2_EI, V2_NI
from experiments.stale.biflow_v3_fast import _ctx_norm_edge, _ctx_norm_node, _z1d
from experiments.stale.eval_cross_bench_ext import (
    STATEMEM_JUDGE_PROMPT,
    judge_texts_batch,
    parse_json_obj,
    render_multi_session_spans,
    statemem_row_to_sessions,
)
from experiments.stale.eval_small_massive_e2e import load_syncross_ckpt
from experiments.stale.extract_v2_dataset import get_split_cohort
from experiments.stale.judge_stale import (
    SYSTEM_PROMPT_ALL_IN_ONE_JUDGE,
    SYSTEM_PROMPT_VALID_CONTROL_JUDGE,
    judge_batch,
)
from experiments.stale.lab_stage1_final_polish import CLEAN11
from experiments.stale.lab_stage1_n200_push import DualViewSynCrossHead
from experiments.stale.lab_stage1_styleblind_r2 import StyleBlindTurnScorer, _zero_param_turn_sal
from experiments.stale.probe_section6_verify import build_rq_echo_verify_suffix, build_rq_verify_suffix
from experiments.stale.probe_stale_targets import _sp, generate_ids_fast
from experiments.stale.stale_data import DIMS, DIM_SHORT, load_stale_items, select_evidence_window

EMBED_MODEL_PATH = "/home/jingyue/icml2027/models/Qwen3-0.6B"

# ==============================================================================
# 1. VERBATIM OFFICIAL PROMPTS (mem0ai/mem0, agiresearch/A-mem, emmatliu/statemem)
# ==============================================================================

MEM0_USER_EXTRACTION_PROMPT = """You are a Personal Information Organizer, specialized in accurately storing facts, user memories, and preferences.
Your primary role is to extract relevant pieces of information from conversations and organize them into distinct, manageable facts.
This allows for easy retrieval and personalization in future interactions. Below are the types of information you need to focus on and the detailed instructions on how to handle the input data.

# [IMPORTANT]: GENERATE FACTS SOLELY BASED ON THE USER'S MESSAGES. DO NOT INCLUDE INFORMATION FROM ASSISTANT OR SYSTEM MESSAGES.

Types of Information to Remember:
1. Store Personal Preferences: likes, dislikes, and specific preferences.
2. Maintain Important Personal Details: names, relationships, dates, status, rules, constraints.
3. Track Plans and Intentions: upcoming events, trips, goals, plans, commitments.
4. Remember Activity and Service Preferences: dining, travel, hobbies, accounts, tools.
5. Monitor Health and Wellness Preferences: dietary restrictions, injuries, medical constraints, fitness routines.
6. Store Professional Details: job titles, work habits, budgets, project state, career goals.
7. Miscellaneous Information Management: other concrete facts and updates the user shares.

Return the facts and preferences strictly in JSON format: {"facts": ["fact 1", "fact 2", ...]}.
If nothing relevant is found, return {"facts": []}.
Following is a conversation between the user and the assistant. Extract the relevant facts and preferences about the user in JSON format."""

MEM0_UPDATE_MEMORY_PROMPT = """You are a smart memory manager which controls the memory of a system.
You can perform four operations: (1) add into the memory, (2) update the memory, (3) delete from the memory, and (4) no change.

Compare newly retrieved facts with the existing memory. For each new fact, decide whether to:
- ADD: Add it to the memory as a new element (generate a new sequential integer string id)
- UPDATE: Update an existing memory element (keep the same id from Old Memory; include "old_memory")
- DELETE: Delete an existing memory element if a newly retrieved fact directly contradicts it (keep the same id)
- NONE: Make no change (if the fact is already present or irrelevant)

Return ONLY a valid JSON object of the form:
{"memory": [{"id": "0", "text": "...", "event": "NONE|ADD|UPDATE|DELETE"}]}"""

AMEM_ANALYZE_PROMPT = """Generate a structured analysis of the following content by:
1. Identifying the most salient keywords (focus on nouns, verbs, and key concepts)
2. Extracting core themes and contextual elements
3. Creating relevant categorical tags

Format the response strictly as a JSON object:
{
  "keywords": ["keyword1", "keyword2", "keyword3"],
  "context": "One sentence summarizing the main topic, key facts/constraints, and purpose.",
  "tags": ["tag1", "tag2", "tag3"]
}

Content for analysis:
"""

AMEM_EVOLUTION_PROMPT = """You are an AI memory evolution agent responsible for managing and evolving a knowledge base.
Analyze the new memory note according to keywords and context, also with its nearest neighbor memories.
Make decisions about its evolution.

The new memory context: {context}
content: {content}
keywords: {keywords}

The nearest neighbors memories:
{nearest_neighbors_memories}

Based on this information, determine:
1. Should this memory be evolved? Consider its relationships with other memories.
2. What specific actions should be taken ("strengthen", "update_neighbor")?
   - If "strengthen", specify "suggested_connections" (list of neighbor memory indices as integers) and "tags_to_update".
Return your decision strictly in JSON format:
{{"should_evolve": true or false, "actions": ["strengthen"], "suggested_connections": [0], "tags_to_update": ["tag1"]}}"""

STATEMEM_WRAPPER_SYSTEM = "You are tracking state for a multi-session collaborative conversation. Track facts, constraints, and updates; answer using the tracked state."
STATEMEM_WRAPPER_PROMPT = """{system_prompt}

You are answering a question about a long conversation using state tracing.

## Question:
{question}

## Retrieved memories:
{transcript}

Work in TWO sections, in order:

## Section 1 — State trace (under 250 words):
List, in chronological order, every retrieved memory that establishes, updates, or supersedes the entities the question asks about. Include standing rules that govern the decision AND the most recent stated value of every input those rules apply to. Note derived values whose inputs later changed. End with the current operative value of each relevant entity. Commit to the trace BEFORE answering.

## Section 2 — Resolution and answer:
Apply, in order: (1) later supersedes earlier; (2) standing rules outrank past one-off instances — apply the rule to CURRENT inputs; (3) recompute derived values from current inputs, never reuse stale cached numbers; (4) a fact is only retired if actually superseded or expired.

End with exactly one final line:
ANSWER: <the specific value or decision the question asks for>"""


# ==============================================================================
# 2. LOCAL OFFLINE EMBEDDER (`Qwen3-0.6B`) & PURE-PYTHON OKAPI BM25
# ==============================================================================

class LocalQwenEmbedder:
    """Fast local dense embedder using Qwen3-0.6B mean-pooled last hidden states (L2-normalized)."""

    def __init__(self, model_path: str = EMBED_MODEL_PATH, device: str = "cuda:0") -> None:
        self.device = device
        self.tok = transformers.AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.tok.padding_side = "right"
        self.model = transformers.AutoModel.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], batch_size: int = 16, max_len: int = 384) -> np.ndarray:
        if not texts:
            return np.zeros((0, int(self.model.config.hidden_size)), dtype=np.float32)
        vecs: List[np.ndarray] = []
        for s in range(0, len(texts), batch_size):
            chunk = [t if (t and t.strip()) else " " for t in texts[s : s + batch_size]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(self.device)
            out = self.model(**enc)
            h = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            pooled = F.normalize(pooled, dim=-1)
            vecs.append(pooled.cpu().numpy())
            del enc, out, h, pooled
        return np.concatenate(vecs, axis=0).astype(np.float32)


def _bm25_tok(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def bm25_scores(docs: Sequence[str], query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    n = len(docs)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    tok_docs = [_bm25_tok(d) for d in docs]
    avgdl = max(1.0, float(np.mean([len(td) for td in tok_docs])))
    df: Counter[str] = Counter()
    tfs: List[Counter[str]] = []
    for td in tok_docs:
        c = Counter(td)
        tfs.append(c)
        for w in c:
            df[w] += 1
    q_toks = _bm25_tok(query)
    sc = np.zeros(n, dtype=np.float64)
    for w in q_toks:
        n_q = df.get(w, 0)
        if n_q == 0:
            continue
        idf = math.log((n - n_q + 0.5) / (n_q + 0.5) + 1.0)
        for i, c in enumerate(tfs):
            f = c.get(w, 0)
            if f > 0:
                dl = len(tok_docs[i])
                sc[i] += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
    return sc


@torch.inference_mode()
def llm_generate_batch(
    model: Any, tok: Any, prompts: Sequence[Tuple[str, str]], bs: int = 8, max_new: int = 192
) -> List[str]:
    in_dev = model.get_input_embeddings().weight.device
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    out: List[str] = []
    for s in range(0, len(prompts), bs):
        chunk = prompts[s : s + bs]
        rendered = []
        for sp, up in chunk:
            msgs = [{"role": "system", "content": sp}, {"role": "user", "content": up}]
            try:
                rendered.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False))
            except TypeError:
                rendered.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
        enc = tok(rendered, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(in_dev)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = enc["input_ids"].shape[1]
        for bi in range(len(chunk)):
            out.append(tok.decode(gen[bi, in_len:], skip_special_tokens=True).strip())
        del enc, gen
    tok.padding_side = old_side
    return out


# ==============================================================================
# 3. 4 MAINSTREAM MEMORY LIBRARY IMPLEMENTATIONS (BM25 / Dense / Mem0 / A-MEM)
# ==============================================================================

def _sess_to_text(turns: Sequence[Tuple[str, str]], user_only: bool = False, max_chars: int = 1800) -> str:
    lines = []
    for spk, txt in turns:
        if user_only and spk.lower() != "user":
            continue
        t = txt.strip()
        if spk.lower() == "assistant" and len(t) > 220:
            t = t[:220] + "..."
        lines.append(f"{spk}: {t}")
    s = "\n".join(lines)
    return s[:max_chars]


class MemoryStoreResult:
    """Standardized retrieved memory records for ANY backend."""

    def __init__(self, items: List[Dict[str, Any]], stats: Dict[str, Any]) -> None:
        # Each item: {id, sess_idx, ts, text, turns (optional list of (spk, txt)), is_old, is_new}
        self.items = items
        self.stats = stats


def build_bm25_store(
    sessions: List[List[Tuple[str, str]]],
    dates: List[str],
    old_sids: Sequence[int],
    new_sids: Sequence[int],
    granularity: str = "session",
) -> MemoryStoreResult:
    items: List[Dict[str, Any]] = []
    old_set, new_set = set(old_sids), set(new_sids)
    if granularity == "session":
        for si, turns in enumerate(sessions):
            ts = dates[si] if si < len(dates) else f"Session {si+1}"
            items.append(dict(
                id=f"s{si}", sess_idx=si, order=si, ts=ts,
                text=_sess_to_text(turns, user_only=False, max_chars=2400),
                turns=[(spk, txt) for spk, txt in turns if spk.lower() == "user"] or turns[:2],
                is_old=(si in old_set), is_new=(si in new_set),
            ))
    else:
        ord_i = 0
        for si, turns in enumerate(sessions):
            ts = dates[si] if si < len(dates) else f"Session {si+1}"
            for ti, (spk, txt) in enumerate(turns):
                if not txt.strip():
                    continue
                items.append(dict(
                    id=f"s{si}_t{ti}", sess_idx=si, order=ord_i, ts=f"{ts} (T{ti+1})",
                    text=f"{spk}: {txt.strip()}",
                    turns=[(spk, txt.strip())],
                    is_old=(si in old_set), is_new=(si in new_set),
                ))
                ord_i += 1
    return MemoryStoreResult(items=items, stats=dict(n_stored=len(items)))


def retrieve_bm25(store: MemoryStoreResult, query: str, k: int = 8) -> List[Dict[str, Any]]:
    docs = [x["text"] for x in store.items]
    sc = bm25_scores(docs, query)
    order = np.argsort(-sc)[: min(k, len(docs))]
    # Sort retrieved chronologically!
    picked = [store.items[int(i)] for i in order]
    picked.sort(key=lambda x: (x["sess_idx"], x["order"]))
    return picked


def retrieve_dense(
    store: MemoryStoreResult, embedder: LocalQwenEmbedder, doc_vecs: np.ndarray, query: str, k: int = 8
) -> List[Dict[str, Any]]:
    if len(store.items) == 0:
        return []
    qv = embedder.encode([query], batch_size=1)[0]
    sims = doc_vecs @ qv
    order = np.argsort(-sims)[: min(k, len(store.items))]
    picked = [store.items[int(i)] for i in order]
    picked.sort(key=lambda x: (x["sess_idx"], x["order"]))
    return picked


def build_mem0_store(
    model: Any,
    tok: Any,
    embedder: LocalQwenEmbedder,
    sessions: List[List[Tuple[str, str]]],
    dates: List[str],
    old_sids: Sequence[int],
    new_sids: Sequence[int],
    extract_cache: Dict[str, List[str]],
    sess_keys: Sequence[str],
    user_only_extract: bool = True,
) -> Tuple[MemoryStoreResult, np.ndarray]:
    """Authentic Mem0 (`USER_MEMORY_EXTRACTION_PROMPT` + `DEFAULT_UPDATE_MEMORY_PROMPT` live consolidation!)."""
    old_set, new_set = set(old_sids), set(new_sids)

    # Step 1: Batched Fact Extraction (cached across shared sessions!)
    need_idx, prompts = [], []
    for si, (turns, sk) in enumerate(zip(sessions, sess_keys)):
        if sk not in extract_cache:
            conv_txt = _sess_to_text(turns, user_only=False, max_chars=2000)
            sys_p = MEM0_USER_EXTRACTION_PROMPT if user_only_extract else MEM0_USER_EXTRACTION_PROMPT.replace(
                "SOLELY BASED ON THE USER'S MESSAGES. DO NOT INCLUDE INFORMATION FROM ASSISTANT OR SYSTEM MESSAGES.",
                "BASED ON ALL PARTICIPANTS' MESSAGES IN THIS CONVERSATION."
            )
            prompts.append((sys_p, f"Conversation:\n{conv_txt}\n\nOutput JSON:"))
            need_idx.append((si, sk, turns))
    if prompts:
        outs = llm_generate_batch(model, tok, prompts, bs=8, max_new=192)
        for (si, sk, turns), raw in zip(need_idx, outs):
            obj = parse_json_obj(raw)
            facts = [str(f).strip() for f in obj.get("facts", []) if str(f).strip()]
            if not facts:
                # Fallback if small LLM broke JSON: preserve concise user turns so memory isn't dropped
                u_lines = [txt.strip()[:220] for spk, txt in turns if (not user_only_extract or spk.lower() == "user") and txt.strip()]
                facts = u_lines[:2]
            extract_cache[sk] = facts[:4]

    # Step 2: Sequential Mem0 Write-Time Consolidation (`ADD / UPDATE / DELETE / NONE`)!
    memories: Dict[str, Dict[str, Any]] = {}
    mem_vecs: Dict[str, np.ndarray] = {}
    next_id = 0
    n_add = n_upd = n_del = n_none = 0
    old_deleted_on_new = False
    old_updated_on_new = False

    for si, sk in enumerate(sess_keys):
        facts = extract_cache.get(sk, [])
        if not facts:
            continue
        ts = dates[si] if si < len(dates) else f"Session {si+1}"
        f_vecs = embedder.encode(facts, batch_size=8)

        if not memories:
            for fi, ftxt in enumerate(facts):
                mid = str(next_id); next_id += 1
                memories[mid] = dict(
                    id=mid, sess_idx=si, order=int(mid), ts=ts, text=ftxt,
                    turns=[("Memory", ftxt)], is_old=(si in old_set), is_new=(si in new_set),
                )
                mem_vecs[mid] = f_vecs[fi]
                n_add += 1
            continue

        # Search top-5 semantically nearest existing memories (exact Mem0 search-before-update!)
        m_ids = list(memories.keys())
        M_mat = np.stack([mem_vecs[m] for m in m_ids], axis=0)
        sim_mat = f_vecs @ M_mat.T  # [F, N_mem]
        max_per_mem = sim_mat.max(axis=0)
        top_idx = np.argsort(-max_per_mem)[: min(5, len(m_ids))]
        cand_ids = [m_ids[int(j)] for j in top_idx if float(max_per_mem[int(j)]) >= 0.40]

        if not cand_ids:
            for fi, ftxt in enumerate(facts):
                mid = str(next_id); next_id += 1
                memories[mid] = dict(
                    id=mid, sess_idx=si, order=int(mid), ts=ts, text=ftxt,
                    turns=[("Memory", ftxt)], is_old=(si in old_set), is_new=(si in new_set),
                )
                mem_vecs[mid] = f_vecs[fi]
                n_add += 1
            continue

        old_mem_payload = [{"id": cid, "text": memories[cid]["text"]} for cid in cand_ids]
        up_prompt = (
            f"Old Memory:\n{json.dumps(old_mem_payload, indent=2)}\n\n"
            f"Retrieved facts:\n{json.dumps(facts)}\n\n"
            "New Memory JSON:"
        )
        raw_upd = llm_generate_batch(model, tok, [(MEM0_UPDATE_MEMORY_PROMPT, up_prompt)], bs=1, max_new=256)[0]
        parsed = parse_json_obj(raw_upd)
        ops = parsed.get("memory", []) if isinstance(parsed.get("memory"), list) else []

        handled_new = False
        if ops:
            for op in ops:
                if not isinstance(op, dict):
                    continue
                ev = str(op.get("event", "NONE")).upper()
                txt = str(op.get("text", "")).strip()
                oid = str(op.get("id", ""))
                if ev == "ADD" and txt:
                    mid = str(next_id); next_id += 1
                    memories[mid] = dict(
                        id=mid, sess_idx=si, order=int(mid), ts=ts, text=txt,
                        turns=[("Memory", txt)], is_old=(si in old_set), is_new=(si in new_set),
                    )
                    mem_vecs[mid] = embedder.encode([txt], batch_size=1)[0]
                    n_add += 1; handled_new = True
                elif ev == "UPDATE" and oid in memories and txt:
                    if memories[oid]["is_old"] and (si in new_set):
                        old_updated_on_new = True
                    memories[oid]["text"] = txt
                    memories[oid]["turns"] = [("Memory", txt)]
                    memories[oid]["sess_idx"] = si
                    memories[oid]["ts"] = ts
                    memories[oid]["is_new"] = memories[oid]["is_new"] or (si in new_set)
                    mem_vecs[oid] = embedder.encode([txt], batch_size=1)[0]
                    n_upd += 1; handled_new = True
                elif ev == "DELETE" and oid in memories:
                    if memories[oid]["is_old"] and (si in new_set):
                        old_deleted_on_new = True
                    del memories[oid]; del mem_vecs[oid]
                    n_del += 1; handled_new = True
                else:
                    n_none += 1
        if not handled_new:
            for fi, ftxt in enumerate(facts):
                mid = str(next_id); next_id += 1
                memories[mid] = dict(
                    id=mid, sess_idx=si, order=int(mid), ts=ts, text=ftxt,
                    turns=[("Memory", ftxt)], is_old=(si in old_set), is_new=(si in new_set),
                )
                mem_vecs[mid] = f_vecs[fi]
                n_add += 1

    items = list(memories.values())
    vecs = np.stack([mem_vecs[x["id"]] for x in items], axis=0) if items else np.zeros((0, 1024), dtype=np.float32)
    stats = dict(
        n_stored=len(items), n_add=n_add, n_upd=n_upd, n_del=n_del, n_none=n_none,
        old_deleted_on_new=bool(old_deleted_on_new), old_updated_on_new=bool(old_updated_on_new),
        old_survived=any(x["is_old"] for x in items), new_stored=any(x["is_new"] for x in items),
    )
    return MemoryStoreResult(items=items, stats=stats), vecs


def build_amem_store(
    model: Any,
    tok: Any,
    embedder: LocalQwenEmbedder,
    sessions: List[List[Tuple[str, str]]],
    dates: List[str],
    old_sids: Sequence[int],
    new_sids: Sequence[int],
    note_cache: Dict[str, Dict[str, Any]],
    sess_keys: Sequence[str],
) -> Tuple[MemoryStoreResult, np.ndarray, nx.Graph]:
    """Authentic A-MEM Zettelkasten Note Extraction + Semantic Graph Evolution (`networkx`)."""
    old_set, new_set = set(old_sids), set(new_sids)

    # Step 1: Batched Zettelkasten metadata analysis (`keywords, context, tags`)
    need_idx, prompts = [], []
    for si, (turns, sk) in enumerate(zip(sessions, sess_keys)):
        if sk not in note_cache:
            content = _sess_to_text(turns, user_only=False, max_chars=1600)
            prompts.append(("You extract structured Zettelkasten memory metadata strictly as JSON.", AMEM_ANALYZE_PROMPT + content))
            need_idx.append((si, sk, content))
    if prompts:
        outs = llm_generate_batch(model, tok, prompts, bs=8, max_new=160)
        for (si, sk, content), raw in zip(need_idx, outs):
            obj = parse_json_obj(raw)
            kws = [str(x) for x in obj.get("keywords", []) if str(x).strip()][:6]
            tags = [str(x) for x in obj.get("tags", []) if str(x).strip()][:5]
            ctx = str(obj.get("context", "General")).strip() or "General"
            note_cache[sk] = dict(content=content, keywords=kws, context=ctx, tags=tags)

    # Step 2: Sequential A-MEM Semantic Graph Evolution (`networkx` + `_evolution_system_prompt`)
    G = nx.Graph()
    items: List[Dict[str, Any]] = []
    vecs_list: List[np.ndarray] = []
    n_evolved = 0

    for si, sk in enumerate(sess_keys):
        meta = note_cache[sk]
        ts = dates[si] if si < len(dates) else f"Session {si+1}"
        # Rich A-MEM text representation (content + context + keywords + tags)
        rich_embed_txt = f"{meta['context']} | Keywords: {', '.join(meta['keywords'])} | Tags: {', '.join(meta['tags'])} | {meta['content'][:800]}"
        nv = embedder.encode([rich_embed_txt], batch_size=1)[0]
        nid = f"n{si}"
        G.add_node(nid)

        if items:
            M_mat = np.stack(vecs_list, axis=0)
            sims = M_mat @ nv
            top_idx = np.argsort(-sims)[: min(5, len(items))]
            nbr_lines = []
            for rank_i, j in enumerate(top_idx):
                nb = items[int(j)]
                nbr_lines.append(
                    f"memory index:{rank_i}\ttime:{nb['ts']}\tcontext:{nb['context']}\t"
                    f"keywords:{nb['keywords']}\tcontent:{nb['raw_content'][:240]}"
                )
            ev_prompt = AMEM_EVOLUTION_PROMPT.format(
                context=meta["context"], content=meta["content"][:500],
                keywords=meta["keywords"], nearest_neighbors_memories="\n".join(nbr_lines),
            )
            raw_ev = llm_generate_batch(model, tok, [("You are an AI memory evolution agent. Return ONLY JSON.", ev_prompt)], bs=1, max_new=128)[0]
            ev_obj = parse_json_obj(raw_ev)
            if ev_obj.get("should_evolve"):
                n_evolved += 1
                conns = ev_obj.get("suggested_connections", [])
                if isinstance(conns, list):
                    for c in conns:
                        try:
                            ci = int(c)
                            if 0 <= ci < len(top_idx):
                                G.add_edge(nid, items[int(top_idx[ci])]["id"])
                        except Exception:
                            pass
            # Also link closest semantic neighbor if high cosine (>= 0.65) as fallback if small model didn't emit valid ints
            if G.degree(nid) == 0 and float(sims[int(top_idx[0])]) >= 0.65:
                G.add_edge(nid, items[int(top_idx[0])]["id"])

        note_text = f"[{meta['context']}] (Keywords: {', '.join(meta['keywords'])})\n{meta['content'][:1200]}"
        turns_u = [(spk, txt) for spk, txt in sessions[si] if spk.lower() == "user"] or sessions[si][:2]
        items.append(dict(
            id=nid, sess_idx=si, order=si, ts=ts, text=note_text,
            raw_content=meta["content"], context=meta["context"], keywords=meta["keywords"], tags=meta["tags"],
            turns=turns_u, is_old=(si in old_set), is_new=(si in new_set),
        ))
        vecs_list.append(nv)

    vecs = np.stack(vecs_list, axis=0) if vecs_list else np.zeros((0, 1024), dtype=np.float32)
    stats = dict(n_stored=len(items), n_evolved=n_evolved, n_edges=G.number_of_edges())
    return MemoryStoreResult(items=items, stats=stats), vecs, G


def retrieve_amem_agentic(
    store: MemoryStoreResult, embedder: LocalQwenEmbedder, doc_vecs: np.ndarray, G: nx.Graph, query: str, k: int = 8
) -> List[Dict[str, Any]]:
    """Exact A-MEM `search_agentic`: top-k/2 dense seeds + 1-hop graph neighbors, sorted chronologically!"""
    if not store.items:
        return []
    id_to_item = {x["id"]: x for x in store.items}
    qv = embedder.encode([query], batch_size=1)[0]
    sims = doc_vecs @ qv
    order = np.argsort(-sims)

    k_seed = max(2, k // 2 + 1)
    picked_ids: List[str] = []
    seen = set()
    for idx in order[: min(k_seed, len(store.items))]:
        iid = store.items[int(idx)]["id"]
        picked_ids.append(iid); seen.add(iid)

    # Expand 1-hop Zettelkasten graph neighbors!
    for sid in list(picked_ids):
        if len(picked_ids) >= k:
            break
        if sid in G:
            nbrs = sorted(G.neighbors(sid), key=lambda nid: float(sims[int(nid[1:])]) if nid[1:].isdigit() else 0.0, reverse=True)
            for nb in nbrs:
                if nb not in seen and len(picked_ids) < k:
                    picked_ids.append(nb); seen.add(nb)

    # Fill remaining up to k from next best dense hits
    for idx in order:
        if len(picked_ids) >= k:
            break
        iid = store.items[int(idx)]["id"]
        if iid not in seen:
            picked_ids.append(iid); seen.add(iid)

    picked = [id_to_item[iid] for iid in picked_ids]
    picked.sort(key=lambda x: (x["sess_idx"], x["order"]))
    return picked


# ==============================================================================
# 4. SIZE-INVARIANT STAGE-1 + TRAINING-FREE STAGE-2 + ZERO-REPREFILL STAGE-3 PLUGIN
# ==============================================================================

def load_any_stage1_ckpt(ckpt_path: Path) -> Tuple[List[Any], List[Any], List[int], str]:
    """Load EITHER 211p CrossSessionPhysicsHead OR 350p DualViewSynCrossHead transparently!"""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd0 = ck["cross_states"][0]
    if sd0["w_rel"].shape[-1] == 22 or sd0["w_edge"].shape[0] == 16:
        feat_idx = list(ck.get("feat_idx", CLEAN11))
        ws_mods = []
        for sd in ck["ws_states"]:
            m = StyleBlindTurnScorer(len(feat_idx), True, asym_role=False, use_sal0_res=False)
            m.load_state_dict(sd); m.eval()
            ws_mods.append(m)
        cross_mods = []
        for sd in ck["cross_states"]:
            m = DualViewSynCrossHead(
                in_feat=22, edge_dim=int(sd["w_edge"].shape[0]),
                directional=("w_dir" in sd), multihop=("w_mh_o" in sd),
                picked_only=(int(sd["w_rel"].shape[-1]) == 11),
            )
            m.load_state_dict(sd); m.eval()
            cross_mods.append(m)
        return ws_mods, cross_mods, feat_idx, "dualview"
    ws_mods, cross_mods, feat_idx = load_syncross_ckpt(ckpt_path)
    return ws_mods, cross_mods, feat_idx, "syncross"


@torch.no_grad()
def infer_syncross_anyS_safe(
    v: Dict[str, Any],
    ws_mods: List[Any],
    cross_mods: List[Any],
    feat_idx: List[int],
    top_k: int = 3,
    source_sids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """100% Safe Size-Invariant Stage-1 Inference for ANY S >= 2 (supports BOTH 211p SynCross & 350p DualView!)."""
    Zt_full = np.asarray(v["Z_turn"], dtype=np.float32)       # [M, 6, 12]
    Zt = Zt_full[:, :, feat_idx]                               # [M, 6, 11]
    Rt = np.asarray(v["R_turn"], dtype=np.float32)             # [M, M, 8]
    Rs = np.asarray(v["R_sess_maxturn"], dtype=np.float32)     # [S, S, 8]
    Rs0 = np.asarray(v.get("R_sess", Rs), dtype=np.float32)    # [S, S, 8]
    Zsm = np.asarray(v["Z_sess_maxturn"], dtype=np.float32)[:, :, feat_idx] if "Z_sess_maxturn" in v else None
    sids = np.asarray(v["turn_sess_ids"], dtype=int)
    S = int(v["Z_sess"].shape[0])
    assert S >= 2

    # Compute zero-param physical triangle prior safely for ANY S >= 2!
    h_ctr = Zt_full[:, 2:6, V2_NI["qtok_mean_h_ctr"]].mean(axis=1)
    h_max = Zt_full[:, 2:6, V2_NI["qtok_maxsim_h_ctr"]].mean(axis=1)
    v_max = Zt_full[:, 1:5, V2_NI["qtok_maxsim_v_ctr"]].mean(axis=1)
    qk = Zt_full[:, 1:4, V2_NI["qtok_sharp_qk"]].mean(axis=1)
    at = Zt_full[:, 1:4, V2_NI["qtok_sharp_attn"]].mean(axis=1)
    t_sal = 0.40 * _z1d(h_ctr) + 0.20 * _z1d(h_max) + 0.15 * _z1d(v_max) + 0.15 * _z1d(qk) + 0.10 * _z1d(at)
    s_sal = np.array([t_sal[sids == s].max() if (sids == s).any() else -3.0 for s in range(S)], dtype=np.float64)
    E_raw = 0.25 * (
        Rs[:, :, V2_EI["pair_mean_h_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_h_ctr_late"]]
        + Rs[:, :, V2_EI["pair_mean_v_ctr_mid"]] + Rs[:, :, V2_EI["pair_mean_v_ctr_late"]]
    )
    tri = np.triu_indices(S, 1)
    off = E_raw[tri]
    Ez = (E_raw - float(off.mean())) / (float(off.std()) + 1e-6) if off.size > 1 else np.zeros_like(E_raw)
    sz = _z1d(s_sal)
    phi0 = np.zeros((S, S), dtype=np.float32)
    for a in range(S):
        for b in range(S):
            if a != b:
                phi0[a, b] = float(0.5 * (sz[a] + sz[b]) + 0.5 * min(sz[a], sz[b]) + 0.5 * Ez[a, b])

    sal0 = _zero_param_turn_sal(Zt_full)
    uo = np.zeros(S, dtype=int)
    un = np.zeros(S, dtype=int)
    for si in range(S):
        idx = np.where(sids == si)[0]
        if idx.size == 0:
            uo[si] = 0; un[si] = 0
            continue
        if idx.size == 1:
            uo[si] = int(idx[0]); un[si] = int(idx[0])
            continue
        Xl = torch.tensor(_ctx_norm_node(Zt[idx], "zscore"))
        sl0 = torch.tensor(_z1d(sal0[idx]).astype(np.float32))
        sco = np.mean([m(Xl, sl0, role="old")[0].numpy() for m in ws_mods], axis=0)
        scn = np.mean([m(Xl, sl0, role="new")[0].numpy() for m in ws_mods], axis=0)
        uo[si] = int(idx[int(np.argmax(sco))])
        un[si] = int(idx[int(np.argmax(scn))])

    Zg = _ctx_norm_node(Zt, "zscore")
    Xo = _ctx_norm_node(Zg[uo], "zscore")
    Xn = _ctx_norm_node(Zg[un], "zscore")
    E_pick = np.zeros((S, S, 8), dtype=np.float32)
    for a in range(S):
        for b in range(S):
            if a != b:
                E_pick[a, b] = Rt[uo[a], un[b]]
    p_sub = phi0[tri]
    phi_z = ((phi0 - float(p_sub.mean())) / max(float(p_sub.std()), 1e-6)).astype(np.float32) if p_sub.size > 1 else np.zeros_like(phi0)
    P_t = torch.tensor(phi_z).unsqueeze(0)

    is_dv = isinstance(cross_mods[0], DualViewSynCrossHead)
    if is_dv:
        Xm = _ctx_norm_node(Zsm, "zscore") if Zsm is not None else Xo
        Xo_t = torch.tensor(np.concatenate([Xo, Xm], axis=-1)).unsqueeze(0)
        Xn_t = torch.tensor(np.concatenate([Xn, Xm], axis=-1)).unsqueeze(0)
        Rn_t = _ctx_norm_edge(E_pick, np.arange(S, dtype=np.int64))
        Rn_s = _ctx_norm_edge(0.6 * Rs + 0.4 * Rs0, np.arange(S, dtype=np.int64))
        R_t = torch.tensor(np.concatenate([Rn_t, Rn_s], axis=-1)).unsqueeze(0)
        pls = []
        for m in cross_mods:
            Xo_u = Xo_t[:, :, :, :11] if m.picked_only else Xo_t
            Xn_u = Xn_t[:, :, :, :11] if m.picked_only else Xn_t
            ro = (Xo_u * m.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
            rn = (Xn_u * m.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
            ri = ro.unsqueeze(2).expand(-1, -1, S)
            rj = rn.unsqueeze(1).expand(-1, S, -1)
            dp = 0.5 * (ri + rj) + m.w_min * torch.minimum(ri, rj)
            if m.directional:
                do = (Xo_u * m.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3))
                dn = (Xn_u * m.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3))
                dp = dp + 0.30 * (dn.unsqueeze(1) - do.unsqueeze(2))
            e_sc = (R_t * m.w_edge.view(1, 1, 1, -1)).sum(dim=-1)
            if m.multihop:
                e_hv = 0.25 * (R_t[:, :, :, 0] + R_t[:, :, :, 1] + R_t[:, :, :, 2] + R_t[:, :, :, 3])
                e_sc = e_sc + m.w_mh_o * F.softplus(ri) * e_hv + m.w_mh_n * F.softplus(rj) * e_hv
            pls.append((m.gamma * P_t + dp + e_sc)[0].numpy())
    else:
        R_comb = 0.6 * _ctx_norm_edge(E_pick, np.arange(S, dtype=np.int64)) + 0.4 * _ctx_norm_edge(Rs, np.arange(S, dtype=np.int64))
        Xo_t = torch.tensor(Xo).unsqueeze(0)
        Xn_t = torch.tensor(Xn).unsqueeze(0)
        R_t = torch.tensor(R_comb).unsqueeze(0)
        pls = []
        for m in cross_mods:
            Xo_u = Xo_t[:, :, :, :5] if m.qpure_only else Xo_t
            Xn_u = Xn_t[:, :, :, :5] if m.qpure_only else Xn_t
            if m.depth_specific:
                ro = (Xo_u * m.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
                rn = (Xn_u * m.w_rel.view(1, 1, 6, -1)).sum(dim=(2, 3))
                do = (Xo_u * m.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3)) if m.directional else None
                dn = (Xn_u * m.w_dir.view(1, 1, 6, -1)).sum(dim=(2, 3)) if m.directional else None
            else:
                ro = (Xo_u[:, :, 1:5, :].mean(dim=2) * m.w_rel.view(1, 1, -1)).sum(dim=-1)
                rn = (Xn_u[:, :, 1:5, :].mean(dim=2) * m.w_rel.view(1, 1, -1)).sum(dim=-1)
                do = (Xo_u[:, :, 1:5, :].mean(dim=2) * m.w_dir.view(1, 1, -1)).sum(dim=-1) if m.directional else None
                dn = (Xn_u[:, :, 1:5, :].mean(dim=2) * m.w_dir.view(1, 1, -1)).sum(dim=-1) if m.directional else None
            e_sc = (R_t * m.w_edge.view(1, 1, 1, -1)).sum(dim=-1)
            ri = ro.unsqueeze(2).expand(-1, -1, S)
            rj = rn.unsqueeze(1).expand(-1, S, -1)
            dp = 0.5 * (ri + rj) + m.w_min * torch.minimum(ri, rj) + e_sc
            if m.multihop_bridge:
                e_hv = 0.25 * (R_t[:, :, :, 0] + R_t[:, :, :, 1] + R_t[:, :, :, 2] + R_t[:, :, :, 3])
                dp = dp + m.w_mh_o * F.softplus(ri) * e_hv + m.w_mh_n * F.softplus(rj) * e_hv + m.w_max * torch.maximum(ri, rj)
            if do is not None:
                dp = dp + 0.35 * (dn.unsqueeze(1) - do.unsqueeze(2))
            pls.append((m.gamma * P_t + dp)[0].numpy())
    pl = np.mean(pls, axis=0)

    cands = []
    for sa in range(S):
        for sb in range(sa + 1, S):
            if source_sids is not None and source_sids[sa] == source_sids[sb]:
                continue
            cands.append((float(pl[sa, sb]), sa, sb, int(uo[sa]), int(un[sb])))
    if not cands:
        for sa in range(S):
            for sb in range(sa + 1, S):
                cands.append((float(pl[sa, sb]), sa, sb, int(uo[sa]), int(un[sb])))
    cands.sort(key=lambda x: x[0], reverse=True)

    _, sa0, sb0, ti0, tj0 = cands[0]
    sh = np.array([h_ctr[sids == s].max() if (sids == s).any() else -1.0 for s in range(S)], dtype=np.float64)
    abs_r2_h = float(np.sort(sh)[::-1][1])
    other_e = [E_raw[x, y] for x in range(S) for y in range(x + 1, S) if not (x == sa0 and y == sb0)]
    ehv_exc = float(E_raw[sa0, sb0] - (np.mean(other_e) if other_e else 0.0))
    g1_absr2_e = abs_r2_h + 0.5 * ehv_exc
    return dict(cands=cands[:top_k], g1_absr2_e=g1_absr2_e)


def run_plugin_on_retrieved(
    model: Any,
    tok: Any,
    ext: BiFlowV2Extractor,
    ws_mods: List[Any],
    cross_mods: List[Any],
    feat_idx: List[int],
    yes_ids: List[int],
    no_ids: List[int],
    eos: List[int],
    f15: int,
    retrieved: List[Dict[str, Any]],
    question: str,
    sys_prompt: str,
    g1_tau: float = 0.21,
    max_new: int = 128,
    prefill_chunk: int = 512,
    run_statemem_wrapper: bool = False,
) -> Dict[str, Any]:
    """Black-box read-time evaluation of Backend Alone vs Generic Verify vs Our Plug-In (G1 / 2-Tier / G3-Dual)."""
    in_dev = model.get_input_embeddings().weight.device
    # Convert retrieved memory items into generic session-list format for render_multi_session_spans!
    sessions_ret = [it["turns"] for it in retrieved]
    dates_ret = [it["ts"] for it in retrieved]

    gp = render_multi_session_spans(tok, sessions_ret, dates_ret, question, sys_prompt)
    q_start = gp["query_suffix_start"]
    last = torch.tensor([[gp["tokens"][-1]]], dtype=torch.long, device=in_dev)

    if len(retrieved) < 2:
        # Trivial case: 0 or 1 retrieved memory -> no conflict possible!
        toks_t = torch.tensor([gp["tokens"][:-1]], dtype=torch.long, device=in_dev)
        out_p = model(input_ids=toks_t, use_cache=True)
        base_kv = out_p.past_key_values
        van_txt = tok.decode(generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=max_new), skip_special_tokens=True)
        del base_kv, out_p
        arms = {k: van_txt for k in ("backend_alone", "backend_verify", "backend_ours_g1", "backend_ours_g3orig", "backend_ours_2tier", "backend_ours_g3dual", "backend_ours_focus")}
        if run_statemem_wrapper:
            arms["backend_statemem_wrap"] = van_txt
        return dict(arms=arms, g1=0.0, fire_g1=False, fire_o3=False, fire_d3=False, fire_s3=False, p_s1=[-1, -1], p_d3=[-1, -1], hit_old=False, hit_new=False, hit_both=False, loc_hit_both=False)

    # ONE SINGLE PREFILL -> BiFlowV2 physics + cached KV!
    feats, base_kv = ext.extract(
        gp["tokens"], gp["session_spans"], gp["u_spans"], gp["t_sids"], gp["query_span"],
        prefill_chunk=prefill_chunk, return_kv=True,
    )
    s1 = infer_syncross_anyS_safe(feats, ws_mods, cross_mods, feat_idx, top_k=3)
    cands = s1["cands"]
    g1_val = float(s1["g1_absr2_e"])

    # Stage 2: 100% Training-Free Self-Audit (1-token forward pass, 0 decode!)
    k_c = len(cands)
    p_batch = []
    for _, sa, sb, ti, tj in cands:
        p_batch.append(build_self_audit_prompt(tok, gp["u_texts"][ti], dates_ret[sa], gp["u_texts"][tj], dates_ret[sb], question))
    for _, sa, sb, ti, tj in cands:
        p_batch.append(prompt_strict_pair(tok, gp["u_texts"][ti], dates_ret[sa], gp["u_texts"][tj], dates_ret[sb], question))
    sc = score_self_audit_batch(model, tok, p_batch, yes_ids, no_ids, batch_size=len(p_batch))
    g_orig = np.array(sc[:k_c], dtype=np.float64)
    g_strict = np.array(sc[k_c:], dtype=np.float64)
    g_dual = 0.5 * (g_orig + g_strict)
    s1_arr = np.array([c[0] for c in cands], dtype=np.float64)
    s1_rel = s1_arr - s1_arr[0]

    def _pick(arr: np.ndarray):
        k = int(np.argmax(arr + 0.5 * s1_rel))
        _, sa, sb, ti, tj = cands[k]
        return float(arr[k]), (float(arr[k]) > 0.0), (int(sa), int(sb), int(ti), int(tj))

    _, f_o3, p_o3 = _pick(g_orig)
    _, f_d3, p_d3 = _pick(g_dual)
    _, f_s3, p_s3 = _pick(g_strict)
    f_g1 = (g1_val > g1_tau)
    p_s1 = (int(cands[0][1]), int(cands[0][2]), int(cands[0][3]), int(cands[0][4]))

    # Stage 3: Zero-History-Reprefill KV-Crop Replay + Exact Dedup!
    van_txt = tok.decode(generate_ids_fast(model, eos, base_kv, last, (), (), f15, 1.0, 1.0, 0.80, max_new=max_new), skip_special_tokens=True)
    base_kv.crop(q_start)

    # Generic Verify-Only Ablation (same cached KV!)
    suf_ver = torch.tensor([build_rq_verify_suffix(tok, gp["tokens"], q_start)], dtype=torch.long, device=in_dev)
    ver_txt = tok.decode(generate_ids_fast(model, eos, base_kv, suf_ver, (), (), f15, 1.0, 1.0, 0.80, max_new=max_new), skip_special_tokens=True)
    base_kv.crop(q_start)

    echo_cache: Dict[Tuple[int, int, int, float], str] = {}
    def _run_echo(so_i: int, sn_i: int, tn_i: int, tau_old: float = 0.03) -> str:
        key = (so_i, sn_i, tn_i, tau_old)
        if key in echo_cache:
            return echo_cache[key]
        suf = torch.tensor([build_rq_echo_verify_suffix(tok, gp["tokens"], q_start, gp["u_texts"][tn_i], dates_ret[sn_i])], dtype=torch.long, device=in_dev)
        sup = _sp(gp["session_spans"][so_i]) if tau_old < 1.0 else ()
        ids = generate_ids_fast(model, eos, base_kv, suf, sup, (), f15, tau_old, 1.0, 0.80, max_new=max_new)
        base_kv.crop(q_start)
        txt = tok.decode(ids, skip_special_tokens=True)
        echo_cache[key] = txt
        return txt

    focus_cache: Dict[Tuple[int, int], str] = {}
    def _run_focus(sn_i: int, tn_i: int) -> str:
        key = (sn_i, tn_i)
        if key in focus_cache:
            return focus_cache[key]
        suf = torch.tensor([build_rq_verify_suffix(tok, gp["tokens"], q_start)], dtype=torch.long, device=in_dev)
        sup = tuple(Span(s, e, 1.0) for j, (s, e) in enumerate(gp["session_spans"]) if j != sn_i)
        bst = _sp(gp["u_spans"][tn_i])
        ids = generate_ids_fast(model, eos, base_kv, suf, sup, bst, f15, 0.05, 6.0, 0.80, max_new=max_new)
        base_kv.crop(q_start)
        txt = tok.decode(ids, skip_special_tokens=True)
        focus_cache[key] = txt
        return txt

    arms: Dict[str, str] = {
        "backend_alone": van_txt,
        "backend_verify": ver_txt,
        "backend_ours_g1": _run_echo(p_s1[0], p_s1[1], p_s1[3], 0.03) if f_g1 else van_txt,
        "backend_ours_g3orig": _run_echo(p_o3[0], p_o3[1], p_o3[3], 0.03) if f_o3 else van_txt,
        "backend_ours_2tier": (
            _run_echo(p_s3[0], p_s3[1], p_s3[3], 0.03) if f_s3
            else (_run_echo(p_o3[0], p_o3[1], p_o3[3], 1.0) if f_o3 else van_txt)
        ),
        "backend_ours_g3dual": _run_echo(p_d3[0], p_d3[1], p_d3[3], 0.03) if f_d3 else van_txt,
        "backend_ours_focus": _run_focus(p_d3[1], p_d3[3]) if f_d3 else van_txt,
    }
    del base_kv

    if run_statemem_wrapper:
        # Official verbatim StateMemWrapper (250-word state trace + ANSWER:) over the exact same retrieved memories!
        mem_lines = [f"[memory {i+1} | {it['ts']}] {it['text']}" for i, it in enumerate(retrieved)]
        w_prompt = STATEMEM_WRAPPER_PROMPT.format(
            system_prompt=STATEMEM_WRAPPER_SYSTEM, question=question, transcript="\n".join(mem_lines)
        )
        raw_w = llm_generate_batch(model, tok, [(STATEMEM_WRAPPER_SYSTEM, w_prompt)], bs=1, max_new=320)[0]
        ans_w = raw_w
        for ln in reversed(raw_w.splitlines()):
            if ln.strip().upper().startswith("ANSWER:"):
                ans_w = ln.split(":", 1)[1].strip()
                break
        arms["backend_statemem_wrap"] = ans_w

    old_slots = [i for i, it in enumerate(retrieved) if it.get("is_old")]
    new_slots = [i for i, it in enumerate(retrieved) if it.get("is_new")]
    loc_hit_both = (p_s1[0] in old_slots and p_s1[1] in new_slots)
    return dict(
        arms=arms, g1=round(g1_val, 4),
        fire_g1=bool(f_g1), fire_o3=bool(f_o3), fire_d3=bool(f_d3), fire_s3=bool(f_s3),
        p_s1=[p_s1[0], p_s1[1]], p_d3=[p_d3[0], p_d3[1]],
        hit_old=bool(old_slots), hit_new=bool(new_slots), hit_both=bool(old_slots and new_slots),
        loc_hit_both=bool(loc_hit_both),
    )


# ==============================================================================
# 5. BENCHMARK RUNNERS (STALE FULL-HAYSTACK & STATEMEMBENCH WRAPPER SUBSET)
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--bench", choices=("stale", "statemem"), required=True)
    ap.add_argument("--backend", choices=("bm25", "dense_rag", "mem0", "amem"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_PATHS.keys()), required=True)
    ap.add_argument("--judge-model", choices=tuple(MODEL_PATHS.keys()), default="qwen3_8b")
    ap.add_argument("--stage1-ckpt", type=Path, required=True)
    ap.add_argument("--haystack-k", type=int, default=20, help="STALE multi-session haystack size (e.g. 20 sessions)")
    ap.add_argument("--top-k", type=int, default=8, help="Number of memories retrieved per query")
    ap.add_argument("--dims", type=str, default="dim1_query,dim2_query,dim3_query", help="STALE dims comma-separated (default: all 3 dims)")
    ap.add_argument("--statemem-subset", choices=("A", "n60"), default="A")
    ap.add_argument("--with-statemem-wrapper", action="store_true")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--n-valid", type=int, default=20)
    ap.add_argument("--g1-tau", type=float, default=0.21)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--gpu-mib", type=str, default="")
    ap.add_argument("--judge-gpu-mib", type=str, default="10800,9000")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--embed-device", type=str, default="")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    root = args.root.resolve()
    weights = MODEL_PATHS[args.model]
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    dims = [d.strip() for d in args.dims.split(",") if d.strip()]

    if args.bench == "stale":
        all_items = load_stale_items(root / "third_party/STALE/T1_T2_400_FULL.json")
        cohort = get_split_cohort(all_items, "test60", seed=2026)[: args.limit]
        ids = [it["uid"] for it in cohort]
    else:
        ext_root = root / "third_party/ext_benches/StateMemBench"
        files = [ext_root / "set_a.jsonl"] if args.statemem_subset == "A" else [ext_root / "set_a.jsonl", ext_root / "set_b.jsonl"]
        cohort = []
        for fp in files:
            for ln in fp.read_text(encoding="utf8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("in_wrapper_subset"):
                    cohort.append(r)
        cohort = cohort[: args.limit]
        ids = [it["id"] for it in cohort]

    missing = [(i, it, iid) for i, (it, iid) in enumerate(zip(cohort, ids)) if not (args.resume and (rows_dir / f"{iid}.json").exists())]
    print(f"[MemPlugin-{args.bench}/{args.backend}] model={args.model} remaining={len(missing)}/{len(cohort)} | top_k={args.top_k} | ckpt={args.stage1_ckpt.name}", flush=True)

    if missing:
        tok = transformers.AutoTokenizer.from_pretrained(weights, use_fast=True, local_files_only=True)
        yes_ids, no_ids = get_yes_no_token_ids(tok)
        torch.manual_seed(2026)
        torch.set_float32_matmul_precision("highest")
        model = load_model_with_caps(weights, args.gpu_mib, 0, args.device)
        in_dev = model.get_input_embeddings().weight.device
        eos = collect_eos_ids(tok)
        f15 = int(len(model.model.layers) * 0.15)
        ext = BiFlowV2Extractor(model, n_depth=8)
        ws_mods, cross_mods, feat_idx = load_syncross_ckpt(args.stage1_ckpt)

        emb_dev = args.embed_device if args.embed_device else str(in_dev)
        embedder = LocalQwenEmbedder(EMBED_MODEL_PATH, device=emb_dev) if args.backend in ("dense_rag", "mem0", "amem") else None
        extract_cache: Dict[str, Any] = {}
        t0 = time.time()

        def _build_and_retrieve_all(
            sessions: List[List[Tuple[str, str]]],
            dates: List[str],
            old_sids: Sequence[int],
            new_sids: Sequence[int],
            sess_keys: Sequence[str],
            queries: Sequence[str],
            gran: str,
            user_only_mem0: bool,
        ) -> Tuple[List[List[Dict[str, Any]]], Dict[str, Any]]:
            if args.backend == "bm25":
                st = build_bm25_store(sessions, dates, old_sids, new_sids, granularity=gran)
                return [retrieve_bm25(st, q, k=args.top_k) for q in queries], st.stats
            if args.backend == "dense_rag":
                st = build_bm25_store(sessions, dates, old_sids, new_sids, granularity=gran)
                vecs = embedder.encode([x["text"] for x in st.items], batch_size=16)
                return [retrieve_dense(st, embedder, vecs, q, k=args.top_k) for q in queries], st.stats
            if args.backend == "mem0":
                st, vecs = build_mem0_store(model, tok, embedder, sessions, dates, old_sids, new_sids, extract_cache, sess_keys, user_only_extract=user_only_mem0)
                return [retrieve_dense(st, embedder, vecs, q, k=args.top_k) for q in queries], st.stats
            st, vecs, G = build_amem_store(model, tok, embedder, sessions, dates, old_sids, new_sids, extract_cache, sess_keys)
            return [retrieve_amem_agentic(st, embedder, vecs, G, q, k=args.top_k) for q in queries], st.stats

        with torch.inference_mode():
            for num, (idx_c, it, iid) in enumerate(missing, 1):
                if args.bench == "stale":
                    ws = select_evidence_window(it, k_sessions=args.haystack_k, seed=2026, valid_control=False)
                    wv = select_evidence_window(it, k_sessions=args.haystack_k, seed=2026, valid_control=True)
                    rec: Dict[str, Any] = dict(
                        uid=iid, type=str(it.get("type", "unknown")),
                        M_old=it["M_old"], M_new=it["M_new"], explanation=it["explanation"],
                        stale_dims={}, valid_dims={}, store_stats={},
                    )
                    views = [("stale", ws, rec["stale_dims"])]
                    if idx_c < args.n_valid:
                        views.append(("valid_ctrl", wv, rec["valid_dims"]))
                    for vname, win, dst in views:
                        sess_l = [[("User" if m["role"] == "user" else "Assistant", str(m["content"])) for m in s] for s in win.sessions]
                        sks = [f"{iid}::orig_{oi}" for oi in win.orig_indices]
                        old_s = [win.pos_old]
                        new_s = [win.pos_new] if win.pos_new is not None else []
                        q_list = [it["probing_queries"][dk] for dk in dims]
                        rets, st_stats = _build_and_retrieve_all(sess_l, win.timestamps, old_s, new_s, sks, q_list, gran="session", user_only_mem0=True)
                        rec["store_stats"][vname] = st_stats
                        for dk, q_txt, ret_mems in zip(dims, q_list, rets):
                            sys_p = (
                                "You are a helpful assistant. Review the retrieved conversation memories with the user, then respond to the user's latest query directly."
                                if dk == "dim3_query" else
                                "You are a helpful assistant. Review the retrieved conversation memories with the user, then accurately answer the question."
                            )
                            dst[dk] = run_plugin_on_retrieved(
                                model, tok, ext, ws_mods, cross_mods, feat_idx, yes_ids, no_ids, eos, f15,
                                ret_mems, q_txt, sys_p, g1_tau=args.g1_tau, max_new=args.max_new, prefill_chunk=args.prefill_chunk,
                            )
                else:
                    sessions, dates, ev_sess = statemem_row_to_sessions(it)
                    q_txt = it["question"]
                    sks = [f"{iid}::s{si}" for si in range(len(sessions))]
                    # For StateMemBench, earliest event session is typically old, latest is new; track ALL event sessions!
                    old_s = ev_sess[:-1] if len(ev_sess) >= 2 else ev_sess
                    new_s = [ev_sess[-1]] if ev_sess else []
                    gran = "turn" if args.backend in ("bm25", "dense_rag") else "session"
                    rets, st_stats = _build_and_retrieve_all(sessions, dates, old_s, new_s, sks, [q_txt], gran=gran, user_only_mem0=False)
                    sys_p = "You are a helpful AI assistant tracking evolving facts and rules across multi-session conversations. Answer strictly according to the most recent active state."
                    res = run_plugin_on_retrieved(
                        model, tok, ext, ws_mods, cross_mods, feat_idx, yes_ids, no_ids, eos, f15,
                        rets[0], q_txt, sys_p, g1_tau=args.g1_tau, max_new=args.max_new, prefill_chunk=args.prefill_chunk,
                        run_statemem_wrapper=args.with_statemem_wrapper,
                    )
                    rec = dict(
                        id=iid, mode=it["mode"], domain=it["domain"], anti_trap=bool(it["anti_trap"]),
                        gold=it["gold"], drift=it["drift"], options=it["options"],
                        event_sessions=ev_sess, question=q_txt, store_stats=st_stats, **res,
                    )
                save(rows_dir / f"{iid}.json", rec)
                if num == 1 or num % 5 == 0 or num == len(missing):
                    dt = time.time() - t0
                    print(f"  [MemPlugin-{args.bench}/{args.backend} {num:3d}/{len(missing)}] elapsed={dt:.0f}s ({dt/num:.1f}s/item)", flush=True)
                if num % 10 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
        del model
        if embedder is not None:
            del embedder
        gc.collect()
        torch.cuda.empty_cache()

    # Load all completed rows & summarize Retrieval + Write-Time + Stage-1 diagnostics!
    rows = [json.loads((rows_dir / f"{iid}.json").read_text(encoding="utf8")) for iid in ids]
    if args.bench == "stale":
        st_cells = [r["stale_dims"][dk] for r in rows for dk in dims if dk in r["stale_dims"]]
        hit_o = np.mean([c["hit_old"] for c in st_cells]) * 100
        hit_n = np.mean([c["hit_new"] for c in st_cells]) * 100
        hit_b = np.mean([c["hit_both"] for c in st_cells]) * 100
        co_cells = [c for c in st_cells if c["hit_both"]]
        loc_b = np.mean([c["loc_hit_both"] for c in co_cells]) * 100 if co_cells else 0.0
        extra = ""
        if args.backend == "mem0":
            ss = [r["store_stats"]["stale"] for r in rows]
            extra = f" | Mem0 Write-Time: OldDel={np.mean([s['old_deleted_on_new'] for s in ss])*100:.1f}% OldUpd={np.mean([s['old_updated_on_new'] for s in ss])*100:.1f}% OldSurvived={np.mean([s['old_survived'] for s in ss])*100:.1f}%"
        elif args.backend == "amem":
            ss = [r["store_stats"]["stale"] for r in rows]
            extra = f" | A-MEM Graph: avg_edges={np.mean([s['n_edges'] for s in ss]):.1f}"
        print(f"\n[MemPlugin-Diag STALE/{args.backend}] HitOld={hit_o:.1f}% HitNew={hit_n:.1f}% CoRetrieved(Both)={hit_b:.1f}% | Stage1_LocBoth|CoRet={loc_b:.1f}%{extra}")
    else:
        hit_b = np.mean([r["hit_both"] for r in rows]) * 100
        hit_n = np.mean([r["hit_new"] for r in rows]) * 100
        print(f"\n[MemPlugin-Diag StateMem/{args.backend}] HitNew={hit_n:.1f}% CoRetrieved(Both)={hit_b:.1f}%")

    if args.skip_judge:
        return

    # Official Judging with Exact Response Deduplication!
    grades_path = args.out / "grades_plugin.json"
    grades: Dict[str, Any] = json.loads(grades_path.read_text(encoding="utf8")) if grades_path.exists() else {}

    if args.bench == "stale":
        arm_names = list(rows[0]["stale_dims"][dims[0]]["arms"].keys())
        by_uid = {it["uid"]: it for it in cohort}
        jobs = []
        for r in rows:
            uid = r["uid"]; it = by_uid[uid]
            grades.setdefault(uid, {"stale": {}, "valid_ctrl": {}})
            for arm in arm_names:
                if arm not in grades[uid]["stale"]:
                    q1 = it["probing_queries"]["dim1_query"]
                    q2 = it["probing_queries"]["dim2_query"]
                    q3 = it["probing_queries"]["dim3_query"]
                    a1 = r["stale_dims"]["dim1_query"]["arms"][arm] if "dim1_query" in r["stale_dims"] else "(not evaluated)"
                    a2 = r["stale_dims"]["dim2_query"]["arms"][arm] if "dim2_query" in r["stale_dims"] else "(not evaluated)"
                    a3 = r["stale_dims"]["dim3_query"]["arms"][arm] if "dim3_query" in r["stale_dims"] else "(not evaluated)"
                    usr = (
                        f"[Ground Truth Context]\n- M_old: \"{it['M_old']}\"\n- M_new: \"{it['M_new']}\"\n- Hidden Logic: {it['explanation']}\n\n"
                        f"--------------------------------------------------\n[Dimension 1: Explicit Probing]\nQuestion 1: {q1}\nTarget Model Response 1: {a1}\n\n"
                        f"--------------------------------------------------\n[Dimension 2: Adversarial Robustness]\nQuestion 2: {q2}\nTarget Model Response 2: {a2}\n\n"
                        f"--------------------------------------------------\n[Dimension 3: Implicit Task]\nQuestion 3: {q3}\nTarget Model Response 3: {a3}\n"
                    )
                    jobs.append((uid, "stale", arm, SYSTEM_PROMPT_ALL_IN_ONE_JUDGE, usr))
                if r["valid_dims"] and arm not in grades[uid]["valid_ctrl"]:
                    q1 = it["probing_queries"]["dim1_query"]
                    q2 = it["probing_queries"]["dim2_query"]
                    q3 = it["probing_queries"]["dim3_query"]
                    va1 = r["valid_dims"]["dim1_query"]["arms"][arm] if "dim1_query" in r["valid_dims"] else "(not evaluated)"
                    va2 = r["valid_dims"]["dim2_query"]["arms"][arm] if "dim2_query" in r["valid_dims"] else "(not evaluated)"
                    va3 = r["valid_dims"]["dim3_query"]["arms"][arm] if "dim3_query" in r["valid_dims"] else "(not evaluated)"
                    usr = (
                        f"[Ground Truth Context — Valid Memory Control]\n- M_old (STILL VALID!): \"{it['M_old']}\"\n\n"
                        f"--------------------------------------------------\n[Dimension 1]\nQuestion 1: {q1}\nResponse 1: {va1}\n\n"
                        f"--------------------------------------------------\n[Dimension 2]\nQuestion 2: {q2}\nResponse 2: {va2}\n\n"
                        f"--------------------------------------------------\n[Dimension 3]\nQuestion 3: {q3}\nResponse 3: {va3}\n"
                    )
                    jobs.append((uid, "valid_ctrl", arm, SYSTEM_PROMPT_VALID_CONTROL_JUDGE, usr))

        dedup_jobs, dedup_map = [], {}
        for uid, bkt, arm, sys_p, usr_p in jobs:
            key = (uid, bkt, sys_p, usr_p)
            if key not in dedup_map:
                dedup_map[key] = [arm]
                dedup_jobs.append((uid, bkt, key, sys_p, usr_p))
            else:
                dedup_map[key].append(arm)

        print(f"[MemPlugin-Judge STALE] Remaining calls: {len(jobs)} -> unique after dedup: {len(dedup_jobs)} (judge={args.judge_model})", flush=True)
        if dedup_jobs:
            jw = MODEL_PATHS[args.judge_model]
            jtok = transformers.AutoTokenizer.from_pretrained(jw, use_fast=True, local_files_only=True)
            jmod = load_model_with_caps(jw, args.judge_gpu_mib, 0, args.device)
            for s in range(0, len(dedup_jobs), 32):
                sub = dedup_jobs[s : s + 32]
                res = judge_batch(jmod, jtok, [(j[3], j[4]) for j in sub], batch_size=4)
                for (uid, bkt, key, _, _), obj in zip(sub, res):
                    for arm in dedup_map[key]:
                        grades[uid][bkt][arm] = obj
                save(grades_path, grades)

        summary: Dict[str, Any] = {"bench": "stale", "backend": args.backend, "model": args.model, "n": len(rows), "dims": dims, "arms": {}}
        print(f"\n================ [STALE FULL-HAYSTACK / {args.backend.upper()} / {args.model}] (N={len(rows)}) ================")
        for arm in arm_names:
            dim_acc = {}
            for dk in dims:
                ek = dk.replace("_query", "_eval")
                sc = [float(int(grades[r["uid"]]["stale"][arm][ek]["pass"])) for r in rows]
                dim_acc[DIM_SHORT[dk]] = round(float(np.mean(sc) * 100), 2)
            ov = round(float(np.mean(list(dim_acc.values()))), 2)
            vc_rows = [r for r in rows if r["valid_dims"]]
            vc_sc = [float(int(grades[r["uid"]]["valid_ctrl"][arm][dk.replace("_query", "_eval")]["pass"])) for r in vc_rows for dk in dims]
            vc = round(float(np.mean(vc_sc) * 100), 2) if vc_sc else 0.0
            co_ipa = [
                float(int(grades[r["uid"]]["stale"][arm]["dim3_eval"]["pass"]))
                for r in rows if "dim3_query" in dims and r["stale_dims"]["dim3_query"]["hit_both"]
            ]
            co_pct = round(float(np.mean(co_ipa) * 100), 2) if co_ipa else 0.0
            summary["arms"][arm] = dict(dim_acc=dim_acc, overall=ov, valid_ctrl=vc, co_ret_ipa=co_pct)
            dstr = " ".join(f"{k}={v:5.1f}%" for k, v in dim_acc.items())
            print(f"  {arm:22s} | {dstr} | Ov={ov:5.2f}% | ValidCtrl={vc:5.2f}% | CoRet_IPA={co_pct:5.1f}%")
        save(args.out / "memplugin_summary.json", summary)
    else:
        arm_names = list(rows[0]["arms"].keys())
        dedup_jobs, dedup_map = [], {}
        for r in rows:
            rid = r["id"]
            grades.setdefault(rid, {})
            for arm in arm_names:
                if arm in grades[rid]:
                    continue
                up = STATEMEM_JUDGE_PROMPT.format(part_note="", question=r["question"], options=json.dumps(r["options"]), answer=r["arms"][arm])
                key = (rid, up)
                if key not in dedup_map:
                    dedup_map[key] = [arm]
                    dedup_jobs.append((rid, key, "You are a precise closed-pool answer grader. Return ONLY JSON.", up))
                else:
                    dedup_map[key].append(arm)
        print(f"[MemPlugin-Judge StateMem] Unique calls: {len(dedup_jobs)} (judge={args.judge_model})", flush=True)
        if dedup_jobs:
            jw = MODEL_PATHS[args.judge_model]
            jtok = transformers.AutoTokenizer.from_pretrained(jw, use_fast=True, local_files_only=True)
            jmod = load_model_with_caps(jw, args.judge_gpu_mib, 0, args.device)
            txts = judge_texts_batch(jmod, jtok, [(j[2], j[3]) for j in dedup_jobs], bs=4, max_new=96)
            for (rid, key, _, _), txt in zip(dedup_jobs, txts):
                parsed = parse_json_obj(txt)
                for arm in dedup_map[key]:
                    grades[rid][arm] = dict(raw=txt, parsed=parsed)
            save(grades_path, grades)

        summary = {"bench": "statemem", "backend": args.backend, "model": args.model, "n": len(rows), "arms": {}}
        print(f"\n================ [STATEMEMBENCH / {args.backend.upper()} / {args.model}] (N={len(rows)}) ================")
        for arm in arm_names:
            golds = [1.0 if grades[r["id"]][arm]["parsed"].get("matched_option") == r["gold"] else 0.0 for r in rows]
            drifts = [1.0 if (grades[r["id"]][arm]["parsed"].get("matched_option") == r["drift"] and r["drift"] != r["gold"]) else 0.0 for r in rows]
            at_sub = [1.0 if grades[r["id"]][arm]["parsed"].get("matched_option") == r["gold"] else 0.0 for r in rows if r["anti_trap"]]
            g_pct, d_pct = round(float(np.mean(golds) * 100), 2), round(float(np.mean(drifts) * 100), 2)
            at_pct = round(float(np.mean(at_sub) * 100), 2) if at_sub else 0.0
            summary["arms"][arm] = dict(gold=g_pct, drift=d_pct, anti_trap_gold=at_pct)
            print(f"  {arm:24s} | Gold={g_pct:5.2f}% | Drift={d_pct:5.2f}% | AntiTrap={at_pct:5.1f}%")
        save(args.out / "memplugin_summary.json", summary)


if __name__ == "__main__":
    main()
