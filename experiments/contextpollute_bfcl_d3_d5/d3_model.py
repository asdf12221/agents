"""Frozen ContextPollute D3 + D5 on native Qwen3 BFCL requests."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys
import threading

import torch

HERE = Path(__file__).resolve().parent
for folder in ("contextpollute_v19_wed_locator_plus_d5", "contextpollute_dual_gate_v3",
               "contextpollute_v9_d3_rope"):
    sys.path.insert(0, str(HERE.parent / folder))

from run_contextpollute_dual_gate_probe import (
    compute_message_token_spans, get_decoder_layers, get_pre_mlp_module)
from run_contextpollute_gated_eval import build_atomic_tool_turns
from d3_rope_unified import (LowRankBilinearListwiseGate, apply_d5_rope_time_shift_inplace,
                             score_units_d3, select_d3_units)
from run_wed_locator_plus_d5 import (WedModel, clone_kv_to_device, decision_probability,
    free_kv, greedy_decode_from_kv, offload_kv_to_cpu)
from serve_v19_wed_d5_bfcl_mt import (WedLocatorD5Engine, make_openai_handler,
                                     ThreadingHTTPServer)
from mt_protocol import MODEL, BFCL_ID, save

MODE = "d3_d5_neg4096"
DEC = Path("results/contextpollute_v4_qwen8b/v4_method_bundle.pt")
D3 = Path("results/contextpollute_v7_elegant_qwen8b/d3_listwise_gate.pt")
LIMIT = 40960


def weights():
    dec, gate = [torch.load(p, map_location="cpu", weights_only=True) for p in (DEC, D3)]
    if (dec["decision_layer"], list(gate["rcpt_layers"]), gate["rank"], gate["d_model"]) != (24, [16, 20], 64, 4096):
        raise ValueError("Wrong Qwen3-8B probe layers or architecture")
    net = LowRankBilinearListwiseGate(4096, n_layers=2, rank=64).eval()
    net.load_state_dict(gate["full_state"], strict=True)
    w, b = dec["decision_weight"].float(), float(dec["decision_bias"])
    if w.shape != (4096,) or not all(torch.isfinite(v).all() for v in (w, torch.tensor(b), *net.parameters())):
        raise ValueError("Invalid probe tensors")
    return w, b, net


class FrozenD3:
    def __init__(self, model, tokenizer, dest):
        self.model, self.tokenizer, self.dest = model, tokenizer, dest
        self.device = next(model.parameters()).device
        self.theta = float(model.config.rope_theta)
        if (model.config.max_position_embeddings, model.config.hidden_size, self.theta) != (LIMIT, 4096, 1e6):
            raise ValueError("Native Qwen3-8B configuration required")
        self.w, self.b, self.gate = weights()
        self.layers = (16, 20)
        self.decision = 24
        layers = get_decoder_layers(model)
        self.modules = {i: get_pre_mlp_module(layers[i]) for i in (*self.layers, self.decision)}

    @torch.no_grad()
    def prefill(self, msgs, tools, limit, score=True):
        ids, spans = compute_message_token_spans(self.tokenizer, msgs, tools, max_length=0)
        if len(ids) < 2 or len(spans) != len(msgs) or not score or not 0 < limit <= 256:
            raise ValueError("Unexpected request")
        if len(ids) + limit > LIMIT:
            save(self.dest / "overlength.json", dict(prompt_tokens=len(ids), reserved=limit,
                 window=LIMIT, category=self.dest.name, status="held"))
            # The supervisor stops both clients on the marker. Avoid an HTTP retry
            # or a synthetic error response being committed as a completed dialog.
            if threading.current_thread() is not threading.main_thread():
                threading.Event().wait(15)
            raise ValueError(f"Native window exceeded: {len(ids)} + {limit} > {LIMIT}")

        prefix, last = ids[:-1], ids[-1]
        hist = {li: [] for li in self.layers}
        query = {}
        def history_hook(li):
            def capture(module, args):
                hist[li].append(args[0][0].detach().to("cpu", dtype=torch.float32))
            return capture

        def query_hook(li):
            def capture(module, args):
                query[li] = args[0][0, -1].detach().to("cpu", dtype=torch.float32)
            return capture

        base = None
        handles = []
        try:
            for li in self.layers:
                handles.append(self.modules[li].register_forward_pre_hook(history_hook(li)))
            for start in range(0, len(prefix), 4096):
                base = self.model.model(
                    input_ids=torch.tensor([prefix[start:start+4096]], device=self.device),
                    past_key_values=base, use_cache=True).past_key_values
        finally:
            for h in handles:
                h.remove()
        base = offload_kv_to_cpu(base)
        features = [torch.cat(hist.pop(i)) for i in self.layers]
        if any(x.shape != (len(prefix), 4096) for x in features):
            raise ValueError("Missing prefix activations")
        # Probe the last prompt token on a private cache. Never append it to the decode cache.
        probe, handles = clone_kv_to_device(base, self.device), []
        try:
            for li, module in self.modules.items():
                handles.append(module.register_forward_pre_hook(query_hook(li)))
            self.model.model(input_ids=torch.tensor([[last]], device=self.device),
                             past_key_values=probe, use_cache=True)
        finally:
            for h in handles:
                h.remove()
            free_kv(probe)
        p = decision_probability(query[self.decision], self.w, self.b)
        scores = score_units_d3(msgs, spans, len(prefix), features, self.gate,
                                build_atomic_tool_turns, hq_list=[query[i] for i in self.layers])
        selected = select_d3_units(scores, threshold=0.5, max_units=0) if p >= 0.5 else []
        return base, last, selected, dict(prompt_tokens=len(ids), p_call=p, scores=scores)

    @torch.no_grad()
    def decode(self, base, last, selected, mode, limit):
        if mode != MODE:
            raise ValueError(mode)
        cache = clone_kv_to_device(base, self.device)
        try:
            apply_d5_rope_time_shift_inplace(cache, selected, delta_pos=-4096.0,
                                              rope_theta=self.theta, start_layer_frac=0.15)
            return greedy_decode_from_kv(self.model, self.tokenizer, last, cache, max_new_tokens=limit)
        finally:
            free_kv(cache)


class D3Engine(WedLocatorD5Engine):
    # Share the v19 tokenizer, call parsing, trace format and local FC transport.
    def __init__(self, dest):
        self.args = SimpleNamespace(mode=MODE, max_new_tokens=256)
        self.trace = dest / "trace.jsonl"
        self.lock = threading.Lock()
        plain = WedModel(SimpleNamespace(model=str(MODEL), cpu_pilot=False, mode="vanilla"))
        self.runner = FrozenD3(plain.model, plain.tokenizer, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    engine = D3Engine(args.dest)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_openai_handler(engine, BFCL_ID[:-3])) as server:
        print("Serving", MODE, args.port, flush=True)
        server.serve_forever()
