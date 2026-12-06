import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from diagnose import make_env, formatted

@torch.inference_mode()
def score_all(model, tokenizer, prompt, candidates):
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    tokens = [tokenizer.encode(a,add_special_tokens=False)+[eos] for a in candidates]
    scores, logits = [], []
    for action in tokens:
        suffix = torch.tensor([action],device="cuda:0")
        ids = torch.cat((prompt.input_ids,suffix),dim=1)
        out = model(input_ids=ids, use_cache=False, logits_to_keep=len(action)+1)
        step_logits = out.logits[0,:-1,:].float()
        value = step_logits.log_softmax(-1).gather(1, suffix[0,:,None]).mean()
        scores.append(float(value))
        logits.append(step_logits.cpu())
    return tokens, scores, logits

def compare(model, tok, opening, prior, commands, seen, raw):
    candidates = [raw] + [a for a in commands if a != raw and a not in seen]
    if len(candidates) < 2:
        candidates = [raw] + [a for a in commands if a != raw]
    if len(candidates) < 2:
        return {}
    prompt = formatted(tok, opening, prior, commands)
    ids, scores, logits = score_all(model,tok,prompt,candidates)
    ranks = sorted(range(1,len(candidates)),key=lambda i:scores[i],reverse=True)
    best = ranks[0]
    difference_at = next(i for i,(a,b) in enumerate(zip(ids[0],ids[best])) if a!=b)
    distribution = (logits[0][difference_at]/0.6).topk(50).values.softmax(0)
    nucleus = 1 + int((distribution.cumsum(0) < 0.95).sum())
    return {"nucleus":nucleus,"top1_after_topk_temperature":float(distribution[0]),
            "candidate_gap_mean_logp":scores[0]-scores[best],
            "best_alternatives":[[candidates[i],scores[i]] for i in ranks[:3]],
            "repeated_mean_logp":scores[0],"contrast_token_position":difference_at}

def main():
    p=argparse.ArgumentParser()
    for k in ("model","data","baseline","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,device_map={"":"cuda:0"},local_files_only=True).eval()
    from publishing_queue import run as run_queue
    try:
        run_queue(model, tok, a.out.parent / "publishing_queue.json")
    except (AssertionError, RuntimeError, TypeError):
        import traceback
        traceback.print_exc()
    from cache_pilot import run as run_cache
    try:
        run_cache(model, tok, a.out.parent / "later_action_cache.json")
    except (ValueError, AssertionError, AttributeError, RuntimeError, TypeError):
        import traceback
        traceback.print_exc()
    from goal_scope import run as run_scope
    try:
        run_scope(model, tok, a.out.parent / "goal_scope.json")
    except (ValueError, AssertionError, AttributeError, RuntimeError, TypeError):
        import traceback
        traceback.print_exc()
    from cross_rule import run as run_cross_rule
    try:
        run_cross_rule(model, tok, a.out.parent / "cross_rule.jsonl")
    except (AttributeError, RuntimeError, TypeError):
        import traceback
        traceback.print_exc()
    from bfcl_gate import run as run_gate
    try:
        run_gate(model, tok, a.out.parent / "bfcl_data", a.out.parent / "bfcl_gate.json")
    except (ValueError, AttributeError, RuntimeError, TypeError):
        import traceback
        traceback.print_exc()
    from state_recovery import run as run_recovery
    try:
        run_recovery(model, tok, a.data, a.out.parent / "episodes.jsonl",
                     a.out.parent / "state_recovery.jsonl")
    except (AssertionError, RuntimeError, TypeError):
        import traceback
        traceback.print_exc()
    from bfcl_pilot import run as run_bfcl
    run_bfcl(model,tok,a.out.parent/"bfcl_data",a.out.parent)
    with a.out.open("x") as f:
        for path in sorted((a.baseline/"episodes").glob("*.json"))[:4]:
            row=json.loads(path.read_text())
            trace=row["trace"]
            majority=Counter(x["raw"] for x in trace).most_common(1)[0][0]
            env=make_env(a.data/row["game_id"])
            try:
                state=env.reset()
                opening=state.feedback
                seen=set()
                count=0
                for i, step in enumerate(trace):
                    commands=sorted(state.admissible_commands)
                    cmd=step["raw"].strip().lower()
                    assert (cmd in commands) == step["valid"]
                    if step["raw"] == majority:
                        count+=1
                        if count in (2,4,11):
                            result=compare(model,tok,opening,trace[:i],commands,seen,cmd)
                            record={"episode":path.stem,"step":i,"occurrence":count,
                                    "action":cmd,"admissible":step["valid"],**result}
                            print(record,flush=True)
                            f.write(json.dumps(record)+"\n")
                            f.flush()
                    seen.add(cmd)
                    if step["valid"]:
                        state,_,_=env.step(cmd)
                        assert state.feedback == step["observation"]
            finally:
                env.close()

if __name__ == "__main__":
    main()
